// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 katari and contributors
// Preview the plan from the current widgets, links and server calibration.
// Queue-time checks use the actual inputs and live free VRAM on the backend.

import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { ramHistorySlotsOf } from "./vram_plan_core.js";
import { buildPlan, nearestDimensions, checkFrames, budgetSuggestions, audioOrderOf, pregateOf, textVisionBoundaryOf, apiGraphFromEditor, videoDecodeOf, tokenEstimateCheck, spectrumHistorySlotsOf, SAMPLING_NORMAL } from "./vram_plan_core.js";

const PLANNER_TYPE = "H3SamplingPlanner";
const CONSUMER_TYPE = "MiniMaxH3ImageToVideo";
const FRAMES_OUTPUT = "FRAMES";
const STREAM_DECODE_TYPE = "H3StreamDecodeSave";
const DISPLAY_HEIGHT = 366; // Scroll only for expanded details or longer warnings.
const state = { calibration: null, calibrationError: null, totalVramMib: null, totalVramNote: "未取得", noCudaDevice: false, gpu: null };      // gpu: the lines of the GPU row
const UI_KEY = "h3_vram_plan";       // the key of the ui message of the node (runtime/vram_planner_node.py)

function esc(value) {
    return String(value).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function widgetValue(node, name, fallback) {
    return node.widgets?.find((widget) => widget.name === name)?.value ?? fallback;
}

// an audio guide is in use when the planner's audio_guide is linked to a node that runs and hands an audio on; H3 Audio Guide Input with "(なし)" or use_audio false
// gives none (the backend plans without a guide), and a muted or bypassed source is not in the request
// the same for the first / last frame: a muted or bypassed source (a bypassed Load Image hands nothing on) or H3 Frame Input with "(なし)" or use_image false is no image
const NO_AUDIO = "(なし)", NO_IMAGE = "(なし)";
const OPTIONAL_INPUT_NODES = { H3AudioGuideInput: ["audio", "use_audio", NO_AUDIO], H3FrameInput: ["image", "use_image", NO_IMAGE] };
function inputInUse(planner, name, snapshot) {
    const graph = graphForDisplay(snapshot);
    const input = graph?.[String(planner.id)]?.inputs?.[name];
    if (!isApiLink(input)) return false;
    const source = graph[String(input[0])];
    if (!source) return false;
    const rule = OPTIONAL_INPUT_NODES[source.class_type];
    if (rule) return source.inputs?.[rule[1]] !== false && ![null, undefined, "", rule[2]].includes(source.inputs?.[rule[0]]);
    return true;
}
function audioGuideInUse(planner, snapshot) { return inputInUse(planner, "audio_guide", snapshot); }

// Result identity includes this planner's consumers and their ancestors
// (prompt, media, model files and LoRAs), plus the complete executable wiring.
// Downstream noise seeds and output filenames are not VRAM-plan inputs. File
// contents replaced under the same name still cannot be detected here.
const DISPLAY_WIDGETS = new Set(["vram_plan_status", "audioUI", "upload", "report_text", "h3_plan_controls", "h3_output_controls"]);
// A display pass is synchronous. Share the fully resolved graph only inside
// that call; the next pass and queue events always read current values.
function graphForDisplay(snapshot) {
    if (snapshot?.graph !== undefined) return snapshot.graph;
    if (snapshot?.graphError) throw snapshot.graphError;
    try {
        const graph = app.graph ? apiGraphFromEditor(app.graph._nodes ?? app.graph.nodes ?? [], app.graph.links ?? {}, { rootGraph: app.graph, includeWidgets: true }) : null;
        if (snapshot) snapshot.graph = graph;
        return graph;
    } catch (error) {
        if (snapshot) snapshot.graphError = error;
        throw error;
    }
}

const isApiLink = (value) => Array.isArray(value) && value.length === 2 && ["number", "string"].includes(typeof value[0]) && Number.isInteger(value[1]);
const sortedInputs = (inputs, predicate) => Object.entries(inputs ?? {}).filter(([name, value]) => !DISPLAY_WIDGETS.has(name) && predicate(value, name)).sort(([a], [b]) => a.localeCompare(b));

function fingerprintGraph(graph, plannerId) {
    const ids = new Set();
    const walk = (id) => {
        const stack = [String(id)];
        while (stack.length) {
            const current = stack.pop();
            if (ids.has(current) || !graph?.[current]) continue;
            ids.add(current);
            for (const value of Object.values(graph[current].inputs ?? {})) if (isApiLink(value)) stack.push(String(value[0]));
        }
    };
    walk(plannerId);
    // Include each direct consumer and its ancestors.  This covers the prompt,
    // model files and additional LoRA stack, including across subgraph borders.
    // Another independent planner's widget values do not belong to this plan.
    for (const [id, node] of Object.entries(graph ?? {})) {
        if (Object.values(node.inputs ?? {}).some((value) => isApiLink(value) && String(value[0]) === String(plannerId))) walk(id);
    }
    const values = [...ids].sort().map((id) => [id, sortedInputs(graph[id].inputs, (value) => !isApiLink(value))]);
    // All connections affect which decoder and phase boundaries execute. Only
    // the rule-bearing literals belong here; unrelated seed/save widgets do not.
    const structure = Object.entries(graph ?? {}).sort(([a], [b]) => a.localeCompare(b)).map(([id, node]) => [id, node.class_type,
        sortedInputs(node.inputs, (value, name) => isApiLink(value)
            || ((node.class_type === 'H3FinalLayerPreGate' || node.class_type === 'H3SamplingBackendApply') && name === 'final_layer')
            || (node.class_type === 'H3TextVisionBoundary' && name === 'mode'))]);
    return JSON.stringify({ values, structure });
}

function fingerprintOf(planner, snapshot = null) {
    if (snapshot?.fingerprints?.has(planner)) return snapshot.fingerprints.get(planner);
    let fingerprint = null;
    try { fingerprint = fingerprintGraph(graphForDisplay(snapshot), planner.id); }
    catch (error) { /* An unreadable graph must never validate an older result. */ }
    if (snapshot?.fingerprints) snapshot.fingerprints.set(planner, fingerprint);
    return fingerprint;
}

// the fingerprints of the planners at each queue, by prompt id (a run started elsewhere has none)
const queuedFingerprints = new Map();
// the nodes ComfyUI took from its cache in each prompt (the "execution_cached" message, sent before the nodes run), and the prompts queued from this page that have not ended
const cachedByPrompt = new Map();
const pendingPrompts = new Set();
const queueCalls = new Set();      // completion events can beat the HTTP queue response
// One arithmetic result per live planner. Weak keys let deleted nodes and their
// plans go away; this never caches a backend/live-VRAM check or graph state.
const displayPlans = new WeakMap();
const REPORT_TYPE = "H3PlanReportView";
function hookQueue() {
    if (api.h3PlanQueueHooked || typeof api.queuePrompt !== "function") return;
    api.h3PlanQueueHooked = true;
    const original = api.queuePrompt;
    api.queuePrompt = async function (...args) {
        const fps = {};
        // The queued API prompt is authoritative: graphToPrompt may already have
        // advanced seed widgets or serialized promoted inputs before this hook.
        const sent = args[1]?.output;
        const snapshot = { fingerprints: new Map(), ...(sent && typeof sent === "object" ? { graph: sent } : {}) };
        for (const n of app.graph?._nodes ?? []) if (n.type === PLANNER_TYPE) fps[String(n.id)] = fingerprintOf(n, snapshot);
        const finished = new Set();
        queueCalls.add(finished);
        try {
            const result = await original.apply(this, args);
            if (result?.prompt_id && !finished.has(result.prompt_id)) {
                queuedFingerprints.set(result.prompt_id, fps);
                pendingPrompts.add(result.prompt_id);
            }
            return result;
        } finally {
            queueCalls.delete(finished);
        }
    };
    api.addEventListener("execution_cached", (event) => {
        const d = event?.detail;
        if (!d?.prompt_id) return;
        const ids = new Set((d.nodes ?? []).map(String));
        cachedByPrompt.set(d.prompt_id, ids);
        // a planner taken from the cache may not even be visited (an output after it was cached too): its check did not run again in this prompt
        for (const n of app.graph?._nodes ?? []) if (n.type === PLANNER_TYPE && n.h3Backend && ids.has(String(n.id))) n.h3BackendReplayed = true;
    });
    for (const name of ["execution_success", "execution_error", "execution_interrupted"]) {
        api.addEventListener(name, (event) => {
            const id = event?.detail?.prompt_id;
            if (!id) return;
            // ComfyUI also emits execution_error for a message-bearing
            // ExecutionBlocker while other branches/report nodes can continue.
            if (name === "execution_error" && event.detail.exception_type === "ExecutionBlocked") return;
            for (const finished of queueCalls) finished.add(id);
            pendingPrompts.delete(id);
            // The preceding executed events have already copied the fingerprint
            // and cache flag into each node's result/report. Do not retain every
            // completed queue's full prompt strings and graph for this page's life.
            queuedFingerprints.delete(id);
            cachedByPrompt.delete(id);
        });
    }
    api.addEventListener("status", (event) => { if (event?.detail?.exec_info?.queue_remaining === 0) pendingPrompts.clear(); });
    api.addEventListener("executed", (event) => {
        const d = event?.detail;
        const node = app.graph?.getNodeById?.(d?.node ?? d?.display_node);
        if (!node) return;
        const cached = cachedByPrompt.get(d.prompt_id)?.has(String(node.id)) ?? false;
        if (node.type === REPORT_TYPE) {
            const text = d?.output?.text;
            if (text === undefined) return;
            const joined = Array.isArray(text) ? text.join("") : String(text);
            const planner = reportPlanner(node);
            const prev = node.h3ReportMeta;
            node.h3ReportMeta = {
                text: joined, prompt_id: d.prompt_id, cached, received_at: Date.now(),
                computed_at: cached ? (prev && prev.text === joined ? prev.computed_at : null) : Date.now(),      // a cached report: the time it was computed, when this page saw it
                planner_id: planner ? String(planner.id) : null,
                fp_queued: planner ? (queuedFingerprints.get(d.prompt_id)?.[String(planner.id)] ?? null) : null,
            };
            return;
        }
        const raw = d?.output?.[UI_KEY]?.[0];
        if (!raw || node.type !== PLANNER_TYPE) return;
        try {
            node.h3Backend = JSON.parse(raw);
            if (!cached && !node.h3Backend.pre_run_reused && node.h3Backend.environment) {
                if (recheck === "queued") recheck = "";
            }
            node.h3BackendFp = queuedFingerprints.get(d.prompt_id)?.[String(node.id)] ?? null;      // null: not queued from this page
            node.h3BackendSeen = fingerprintOf(node);
            node.h3BackendReplayed = cached;
        } catch (e) { /* the estimate stays */ }
    });
}

// the planner whose PLAN_REPORT a report view shows (the origin of its input), or null
function reportPlanner(view, snapshot) {
    let graph;
    try { graph = graphForDisplay(snapshot); } catch (error) { return null; }
    const link = graph?.[String(view.id)]?.inputs?.report;
    if (!isApiLink(link) || graph[String(link[0])]?.class_type !== PLANNER_TYPE) return null;
    return app.graph?.getNodeById?.(link[0]) ?? null;
}

function clock(ms) {
    return ms === null || ms === undefined ? "不明" : new Date(ms).toLocaleTimeString("ja-JP", { hour12: false });
}

// Keep the last report visible and flag inputs that may have changed.
// A file replacement under the same name is invisible to the browser.
function reportHeadLines(view, snapshot) {
    const shown = view.h3ReportArea?.value ?? "";
    const m = view.h3ReportMeta;
    if (!shown) return [[], false];
    if (!m || m.text !== shown) return [["前回実行時の PLAN_REPORT(どの実行の結果かを、このページでは確認できません)", "現在の入力とは異なる可能性があります"], true];
    const lines = [`前回実行時の PLAN_REPORT(${clock(m.received_at)} に表示${m.cached ? "・キャッシュから再表示" : ""})`];
    let warn = false;
    if (m.cached) {
        lines.push(`このキューでは planner は再計算されておらず、空き VRAM の確認も行われていません(計算した時刻: ${clock(m.computed_at)})`);
        warn = true;
    }
    const planner = m.planner_id ? app.graph?.getNodeById?.(m.planner_id) : null;
    if (!planner || reportPlanner(view, snapshot) !== planner) {
        lines.push("planner とのつながりが変わったため、現在の入力との対応を確認できません");
        warn = true;
    } else if (m.fp_queued === null) {
        lines.push("どの入力で実行したかを、このページでは確認できません。現在の入力とは異なる可能性があります");
        warn = true;
    } else if (m.fp_queued !== fingerprintOf(planner, snapshot)) {
        lines.push("現在の入力とは異なります(キュー投入後に入力が変わりました)");
        warn = true;
    } else lines.push("現在の入力はキュー投入時と同じです(同じ名前のファイルの中身の差し替えは検知できません)");
    if ([...pendingPrompts].some((id) => id !== m.prompt_id)) {
        lines.push("実行待ちのキューがあります。表示はそれより前の実行の結果です");
        warn = true;
    }
    return [lines, warn];
}

function renderReportHead(view, snapshot) {
    const head = view.h3ReportHead;
    if (!head) return;
    const [lines, warn] = reportHeadLines(view, snapshot);
    const html = lines.map((l) => `<div>${esc(l)}</div>`).join("");
    const color = warn ? COLORS.yellow : "#8d978f";
    if (head.h3Html !== html || head.style.color !== color) {
        head.h3Html = html;
        head.innerHTML = html;
        head.style.color = color;
        head.style.display = lines.length ? "block" : "none";
    }
}

function promptInfo(planner, snapshot) {
    const graph = graphForDisplay(snapshot);
    const slot = planner.outputs?.findIndex((o) => o.name === FRAMES_OUTPUT) ?? -1;
    let best = null;
    for (const [id, target] of Object.entries(graph ?? {})) {
        const length = target.inputs?.length;
        if (target.class_type !== CONSUMER_TYPE || !isApiLink(length) || String(length[0]) !== String(planner.id) || length[1] !== slot) continue;
        let text = target.inputs?.prompt;
        let source = `${CONSUMER_TYPE} (node ${id})`;
        if (isApiLink(text)) {
            const originId = String(text[0]);
            const values = graph[originId]?.inputs ?? {};
            text = ["value", "text", "string", "prompt"].map((name) => values[name]).find((value) => typeof value === "string" && value.length > 0) ?? null;
            source = `a string node (node ${originId}) linked to ${CONSUMER_TYPE} (node ${id})`;
        }
        if (typeof text === "string" && (best === null || text.length > best.chars)) best = { chars: text.length, source };
    }
    return best;
}

function planInputs(planner, snapshot = { fingerprints: new Map() }) {
    const prompt = promptInfo(planner, snapshot);
    const backend = String(widgetValue(planner, "backend", "Kitchen"));
    const spectrumEnabled = Boolean(widgetValue(planner, "spectrum_enabled", false));
    const history = spectrumHistorySlotsOf(graphForDisplay(snapshot), planner.id, spectrumEnabled, Number(widgetValue(planner, "normal_steps", 20)));
    // All four readers need the same synchronous snapshot. Building the entire
    // graph four times on every 200 ms tick only allocates equivalent objects.
    const graph = graphForDisplay(snapshot);
    const aspect = String(widgetValue(planner, "aspect_ratio", "4:3")), scale = Number(widgetValue(planner, "resolution_scale", 1.6)), portrait = Boolean(widgetValue(planner, "portrait_mode", true));
    // the size is computed as MiniMaxH3ResolutionPlanner does (the algorithm of the backend, constants from the calibration file); not yet loaded: no size
    let width = 0, height = 0;
    if (state.calibration) [width, height] = nearestDimensions(state.calibration, aspect, scale, portrait);
    const firstFrame = inputInUse(planner, "first_frame", snapshot);
    const lastFrame = inputInUse(planner, "last_frame", snapshot);
    return {
        aspect_ratio: aspect, resolution_scale: scale, portrait_mode: portrait,
        width, height, frames: Number(widgetValue(planner, "frames", 345)),
        first_frame: firstFrame, last_frame: lastFrame,
        additional_lora_active: additionalLorasInUse(planner, snapshot),
        audio_guide_linked: audioGuideInUse(planner, snapshot),  // Only the backend can inspect the guide at queue time.
        audio_guide_frame_idx: Number(widgetValue(planner, "audio_guide_frame_idx", 0)),
        prompt_chars: prompt ? prompt.chars : null, prompt_chars_source: prompt ? prompt.source : null,
        route: "all_kitchen", vram_profile: String(widgetValue(planner, "vram_profile", "interactive")),
        backend, spectrum_enabled: spectrumEnabled, spectrum_history_slots: history.slots, spectrum_history_note: history.note,
        ram_history_slots: ramHistorySlotsOf(graph, planner.id, spectrumEnabled, Number(widgetValue(planner, "normal_steps", 20))),
        user_headroom_mib: Number(widgetValue(planner, "user_headroom_mib", 2048)),
        allow_uncalibrated: Boolean(widgetValue(planner, "allow_uncalibrated", false)), allow_without_live_check: Boolean(widgetValue(planner, "allow_without_live_check", false)),
        sampling_profile: SAMPLING_NORMAL,
        normal_sampler: widgetValue(planner, "normal_sampler", "res_multistep"),
        normal_steps: Number(widgetValue(planner, "normal_steps", 20)),
        use_user_headroom: widgetValue(planner, "use_user_headroom", true) !== false,      // the switch (a workflow saved before it: on)
        // the video decode the run really uses (an output node and what it needs), from the editor graph; the output classes from /object_info (a known list until it is read)
        video_decode: videoDecodeOf(graph, state.outputClasses ? (c) => state.outputClasses.has(c) : undefined),
        // the order of the decodes: the same judgement as the backend, from the editor's graph turned into the API form; a graph that cannot be read is not calibrated
        audio_order: audioOrderOf(graph),
        // whether the graph runs the FinalLayer self test before the text encode (H3FinalLayerPreGate): the same judgement as the backend
        final_layer_pregate: pregateOf(graph, planner.id).active,
        // Use the baseline formula when the boundary wiring cannot be resolved.
        text_vision_boundary: textVisionBoundaryOf(graph, firstFrame || lastFrame),
        text_tokens: null,       // the live display never counts tokens: the characters give an estimate (the backend's count is the one that decides)
        total_vram_mib: state.totalVramMib, total_vram_source: state.totalVramMib === null ? "unknown" : "/system_stats",
    };
}

function planForDisplay(node, inputs) {
    const calibration = state.calibration;
    const key = JSON.stringify(inputs);
    const previous = displayPlans.get(node);
    if (previous?.calibration === calibration && previous.key === key) return previous;
    // Validate every changed input, including an invalid frame count; a failed
    // computation is never cached and cannot replace the last valid result.
    checkFrames(calibration, inputs.frames);
    const plan = buildPlan(calibration, inputs);
    // The browser cannot count an audio file's rows. Keep the existing warning
    // and never promote the estimate to FIT just because it was cached.
    if (inputs.audio_guide_linked && plan.fit_status === "FIT") plan.fit_status = "PROVISIONAL_AUDIO_GUIDE";
    if (inputs.audio_guide_linked) plan.warnings = ["音声ガイド: 音声ガイドの長さ・rows・VRAM への影響は、キュー投入後に反映されます。現在の数値には音声ガイド分が含まれていません(15 秒のサポート範囲・30 秒の上限の判定も、キュー投入後に backend がファイルを読んで行います)", ...plan.warnings];
    const estimate = tokenEstimateCheck(calibration, inputs, plan);
    // Compute alternatives once per input change, never per repaint.
    const suggestions = plan.fit_status === "NO_FIT" ? budgetSuggestions(calibration, inputs, plan) : null;
    const result = { calibration, key, plan, estimate, suggestions };
    displayPlans.set(node, result);
    return result;
}

const COLORS = { green: "#8fe7bb", yellow: "#ffcf83", red: "#ff9c91", grey: "#b8c7d0" };
const TIGHT_MIB = 1024;
const PHASE_NAMES = {
    spark_probe: "Spark 分割の自己テスト", text_vision_encode: "テキスト・画像の処理", keyframe_vae_encode: "参照画像の処理",
    step1: "生成の最初のステップ", step2_n: "生成の2ステップ目以降",
    final_layer_self_test: "最終層の自己テスト", final_layer_self_test_pregate: "生成前の自己テスト",
    audio_guide_encode: "音声ガイドの処理", video_decode_save: "動画の復元と保存", audio_decode: "音声の復元",
};
const MODE_NAMES = { T2V: "画像なし", F2V: "先頭画像", L2V: "末尾画像", FL2V: "先頭・末尾画像", Ref2VA: "Ref2VA 参照あり" };
const ATTENTION_PATHS = { stock: "標準", rows_gpu: "GPU内で分割", host: "RAM退避" };
function modeOf(first, last) { return first ? (last ? "FL2V" : "F2V") : (last ? "L2V" : "T2V"); }

function peakPhaseOf(phases) {
    let best = null;
    for (const [name, p] of Object.entries(phases ?? {})) if (p.peak_mib != null && (best === null || p.peak_mib > phases[best].peak_mib)) best = name;
    return best;
}

function gib(mib) {
    return Number.isFinite(mib) ? (mib / 1024).toFixed(2) + " GiB" : "—";
}

// Retain MiB near zero: 1 MiB over and 0 MiB remaining must look different.
function size(mib) {
    if (!Number.isFinite(mib)) return "—";
    return Math.abs(mib) < 1024 ? mib.toLocaleString() + " MiB" : gib(mib);
}

function budgetOf(s) {
    return s.total_vram_mib == null ? null : s.total_vram_mib - s.user_headroom_mib - s.margin_mib;
}

function remainingOf(s) {
    const budget = budgetOf(s);
    return budget == null || s.peak_mib == null ? null : budget - s.peak_mib;
}

// The verdict distinguishes the configured budget from the free-memory check
// made with the actual queue. A token-dependent NO_FIT is not final in the UI.
function verdictOf(s, status, check, blocked, estimatedTokens, pendingAudio) {
    const left = remainingOf(s);
    if (check === "stop") return ["空きVRAMが足りず停止しました", COLORS.red];
    if (check === "nvml_unavailable_stop") return ["空きVRAMを取得できず停止しました", COLORS.red];
    if (status === "AUDIO_GUIDE_TOO_LONG") return ["音声ガイドが30秒を超えています", COLORS.red];
    if (status === "HARD_LIMIT") return ["モデルの入力上限を超えています", COLORS.red];
    if (status === "OUTSIDE_CALIBRATION" || (blocked && status !== "NO_FIT")) return ["実行を停止しました", COLORS.red];
    if (s.cpu_mode) return ["CPU起動のためGPUの判定はできません", COLORS.grey];
    if (s.total_vram_mib == null) return ["GPUの総VRAMが不明です", COLORS.grey];
    if (estimatedTokens) return ["プロンプトの長さで判定が変わります", COLORS.yellow];
    if (status === "NO_FIT") return [left < 0 ? "VRAM予算を " + size(-left) + " 超過" : "予算内の経路がありません", COLORS.red];
    if (check === "warn_margin") return ["誤差の見込み分が不足しています", COLORS.yellow];
    if (check === "warn_headroom" || check === "warn") return ["設定した余白に食い込む見込みです", COLORS.yellow];
    if (check === "nvml_unavailable_warn") return ["空きVRAMは未確認です", COLORS.yellow];
    if (!Number.isFinite(left)) return ["VRAMの予算判定は未完了です", COLORS.grey];
    if (left < 0) return ["概算がVRAM予算を超えています", COLORS.yellow];
    if (s.peak_is_lower_bound || s.uncounted?.length) return ["一部の工程が未計算です", COLORS.yellow];
    if (pendingAudio) return ["音声ガイドを除く概算です", COLORS.yellow];
    if (left < TIGHT_MIB) return ["予算内ですが、余裕が少なめです", COLORS.yellow];
    if (s.mode === "Ref2VA") return ["概算は予算内です（Ref2VA 未較正）", COLORS.yellow];
    return ["VRAM予算内です", COLORS.green];
}

function routeOf(s, status, estimatedTokens) {
    if (estimatedTokens) return "判定待ち";
    if (status === "NO_FIT") return "予算内の経路なし";
    if (["HARD_LIMIT", "AUDIO_GUIDE_TOO_LONG", "OUTSIDE_CALIBRATION"].includes(status)) return "未選択";
    if (s.backend === "Kitchen") return "Kitchen・" + (ATTENTION_PATHS[s.kitchen_estimate?.active] ?? "未選択");
    if (s.backend !== "Spark") return "未確認";
    const est = s.spark_estimate;
    if (est?.eligible === false) return "Kitchen（短い入力）";
    return "Spark・" + (ATTENTION_PATHS[est?.active] ?? "未選択");
}

function item(label, value) {
    return '<div class="h3vp-item"><span>' + esc(label) + '</span><strong>' + esc(value) + '</strong></div>';
}

function suggestionsHtml(suggestions) {
    if (!suggestions) return "";
    const option = (kind, label, alt) => {
        if (!alt) return item(label, "予算内の候補なし");
        const settings = kind === "resolution"
            ? alt.frames + "f（約" + (alt.frames / 24).toFixed(1) + "秒）"
            : "倍率 " + alt.resolution_scale + "（" + alt.width + "×" + alt.height + "）";
        return item(label, settings) + '<div class="h3vp-sub">必要VRAM ' + esc(gib(alt.peak_mib)) + " ・ 残り " + esc(size(alt.remaining_mib)) + (alt.remaining_mib < TIGHT_MIB ? "（余裕少）" : "") + '</div>';
    };
    return '<div class="h3vp-suggestions"><strong>予算に合わせる案</strong>　<span>設定は変更しません</span>'
        + '<div data-keep="resolution">' + option("resolution", "解像度を維持", suggestions.keep_resolution) + '</div>'
        + '<div data-keep="duration">' + option("duration", "尺を維持", suggestions.keep_duration) + '</div></div>';
}

function detailsHtml(s, notes) {
    const ram = s.ram_estimate, spark = s.spark_estimate;
    const rows = [];
    if (!s.cpu_mode && state.gpu?.length) rows.push(item("対象GPU", state.gpu.join("　")));
    rows.push(item("VRAM総容量", gib(s.total_vram_mib)),
        item("残す分 / 誤差の見込み", (s.use_user_headroom === false ? "OFF" : size(s.user_headroom_mib)) + " / " + size(s.margin_mib)),
        item("ピークの工程", PHASE_NAMES[s.peak_phase] ?? "未確認"));
    if (ram) {
        rows.push(item("RAMのうち退避用 / 履歴用", size(ram.kitchen_buffer_mib || ram.spill_allocator_mib) + " / " + size(ram.spectrum_mib)),
            item("Private Bytes（別指標）", gib(ram.private_mib)));
        if (ram.phases) {
            for (const [key, label] of [["prepare", "生成準備"], ["step1", "ステップ1"], ["step2_n", "ステップ2以降"]]) {
                const p = ram.phases[key];
                rows.push(item(label + "（物理RAM / Private Bytes）", gib(p.working_set_mib) + " / " + gib(p.private_mib)));
            }
        }
    }
    if (s.effective_sampler) rows.push(item("サンプラー", s.effective_sampler));
    const kitchen = s.kitchen_estimate;
    if (spark?.eligible || kitchen) {
        for (const [path, label] of Object.entries(ATTENTION_PATHS)) {
            const option = (kitchen ?? spark)[path];
            if (!option) continue;
            const comment = option.budget_status === "UNSUPPORTED" ? "（対象外）" : option.uncounted_phases?.length ? "（一部未計算）" : "";
            rows.push(item((kitchen ? "Kitchen・" : "Spark・") + label + " のVRAM", gib(option.workflow_peak_mib) + comment));
        }
    }
    return '<details class="h3vp-details"><summary>計算の内訳</summary>' + rows.join("")
        + '<p>予算は総容量から残す分と誤差の見込みを引いた値です。VRAMの確保は保証されません。</p>'
        + (ram ? '<p>RAM概算はComfyUIの物理RAM使用量（Working Set）のピークを示します。退避用・履歴用は内訳です。Private Bytesは加算しません。</p>' : "")
        + notes.map(n => '<p>' + esc(n) + '</p>').join("")
        + '<p>工程ごとの計算・警告の全文は PLAN_REPORT にあります。</p></details>';
}

// This panel is derived exclusively from the selected planner's executed
// payload. No probes, API polling or cache writes during the display loop.
let recheck = "";
async function requestRecheck() {
    if (recheck === "sending" || recheck === "queued" || state.noCudaDevice) return;
    recheck = "sending";
    try {
        const response = await api.fetchApi("/h3_planner/environment/recheck", {
            method: "POST", headers: { "Content-Type": "application/json" }, body: "{}",
        });
        recheck = response.ok ? "queued" : response.status === 409 ? "busy" : "error";
    } catch {
        recheck = "error";
    }
}

const CHECK_LABELS = { pass: "確認済み", cached: "前回の結果を使用", failed: "失敗", pending: "未確認", skipped: "対象外" };
function displayText(value) {
    if (typeof value !== "string" && typeof value !== "number") return "";
    const text = String(value).trim();
    // Environment output is a user-facing summary, never a raw diagnostic dump.
    if (/([a-z]:[\\/]|\\\\|(?:^|\s)\/[\w.-]+\/|\b(?:GPU-|MIG-|uuid\b)|[0-9a-f]{8}-[0-9a-f]{4}-|[0-9a-f]{32,}|\w+_\w+)/i.test(text)) return "";
    return text.slice(0, 160);
}

function environmentSheet(env, cpu, previous) {
    const checks = Array.isArray(env?.checks) ? env.checks.filter(Boolean) : [];
    const failed = checks.some(c => c.status === "failed");
    const pending = checks.some(c => !["pass", "cached", "skipped", "failed"].includes(c.status));
    const cached = ["disk", "memory"].includes(env?.source) || checks.some(c => c.status === "cached");
    const passed = checks.some(c => c.status === "pass" || c.status === "cached");
    const queued = recheck === "queued" && !cpu;
    const status = queued ? "再検査を予約済み" : failed ? "失敗した項目あり" : cpu ? "GPU試験は未実施" :
        !passed ? "未確認" : pending ? "一部未確認" : cached ? "確認済み・記録を再利用" : "確認済み";
    const color = failed ? COLORS.red : cpu || !passed || queued ? COLORS.grey : pending ? COLORS.yellow : COLORS.green;
    const rows = [];
    if (queued) rows.push("<p>次にPlannerが実行されるときに、選択した経路を再検査します。</p>");
    if (cpu) rows.push("<p>CPUモードではGPUの動作を確認できません。</p>");
    if (env) {
        if (previous || queued) rows.push("<p>下記は以前の判定に含まれていた記録です。</p>");
        const mode = env.mode === "kitchen" ? "Kitchen・" + (ATTENTION_PATHS[env.kitchen_path] ?? "未選択") :
            Object.hasOwn(ATTENTION_PATHS, env.mode) ? "Spark・" + ATTENTION_PATHS[env.mode] : "";
        if (mode) rows.push(item("対象経路", mode + "　·　Spectrum " + (env.spectrum ? "ON" : "OFF")));
        const device = displayText(env.device);
        if (device) rows.push(item("対象デバイス", device));
        for (const [name, version] of Object.entries(env.versions ?? {})) {
            const label = displayText(name), text = displayText(version);
            if (label && text) rows.push(item(label, text));
        }
        for (const c of checks) {
            const detail = displayText(c.detail);
            const label = Object.hasOwn(CHECK_LABELS, c.status) ? CHECK_LABELS[c.status] : "未確認";
            rows.push('<div class="h3vp-check"' + (c.status === "failed" ? ' style="color:' + COLORS.red + '"' : "") + '>'
                + item(displayText(c.label) || "動作確認", label) + (detail ? "<p>" + esc(detail) + "</p>" : "") + "</div>");
        }
        const checked = displayText(env.checked_at);
        if (checked) rows.push(item("検査日時", checked));
        if (env.source === "disk") rows.push(item("確認方法", "保存済みの検査結果"));
        if (env.source === "memory") rows.push(item("確認方法", "今回の起動中に確認済み"));
        if (["fresh", "memory", "disk"].includes(env.source) && Number.isFinite(env.seconds) && env.seconds >= 0) {
            const elapsed = env.seconds >= 1 ? env.seconds.toFixed(2) + " 秒" :
                env.seconds < 0.001 ? "1 ms 未満" : (env.seconds * 1000).toFixed(1) + " ms";
            rows.push(item(cached ? "記録の照合時間" : "検査時間", elapsed));
        }
    } else if (!cpu) rows.push("<p>実行時に選択経路の確認結果を表示します。</p>");
    if (cached) rows.push("<p>同じ環境での検査結果を利用します。空きVRAMは実行時に別途確認します。</p>");
    if (!cpu) {
        rows.push('<button type="button" class="h3vp-recheck"' + (queued || recheck === "sending" ? " disabled" : "") + '>'
            + (recheck === "sending" ? "予約中…" : "次回、環境を再チェック") + "</button>");
        if (recheck === "busy") rows.push('<p role="alert">実行中の処理があります。キューが空になってからもう一度お試しください。</p>');
        if (recheck === "error") rows.push('<p role="alert">再検査を予約できませんでした。接続を確認し、もう一度お試しください。</p>');
    }
    return '<details class="h3vp-environment"><summary>環境チェック　<span style="color:' + color + '">'
        + (previous && !queued ? "前回・" : "") + status + "</span></summary>" + rows.join("") + "</details>";
}

function renderSummary(s, tag, { status, check, blocked, estimatedTokens, pendingAudio, alerts, notes, stockEmbedding, environment, previous, liveCheck }) {
    if (s.uncounted?.length) alerts.push("動画の復元・保存は概算に含まれていません。");
    else if (s.peak_is_lower_bound) alerts.push("概算は計算できた工程のみの値です。");
    if (stockEmbedding) alerts.push("標準の埋め込み処理で増えるVRAMは概算に含まれていません。");
    if (s.model_outside) alerts.push("動画が検証基準の362フレーム（約15秒）を超えています。");
    const [verdict, color] = verdictOf(s, status, check, blocked, estimatedTokens, pendingAudio);
    state.lastColor = color;
    const budget = budgetOf(s), left = remainingOf(s);
    const ratio = budget > 0 && Number.isFinite(s.peak_mib) ? Math.min(100, Math.max(0, s.peak_mib / budget * 100)) : null;
    const stop = check === "stop";
    const shortage = stop && Number.isFinite(liveCheck?.after_prediction_mib) && liveCheck.after_prediction_mib < 0
        ? -liveCheck.after_prediction_mib : null;
    const delta = stop ? (shortage == null ? "空きVRAMを確認してください" :
        (previous ? "前回の確認時に " : "実行直前の空きに対して ") + size(shortage) + " 不足") :
        check === "nvml_unavailable_stop" ? "空きVRAMを確認できません" :
        status === "NO_FIT" && !estimatedTokens ? "このままでは実行できません" :
        left == null ? "予算内の残り —" : left < 0 ? "予算超過 " + size(-left) : "予算内の残り " + size(left);
    const description = s.width + " × " + s.height + "　" + s.frames + "f / " + (s.frames / 24).toFixed(1) + "秒　"
        + s.steps + "ステップ　" + (MODE_NAMES[s.mode] ?? "画像の指定不明");
    const gpu = state.gpu;
    const route = routeOf(s, status, estimatedTokens);
    const more = status === "NO_FIT" ? suggestionsHtml(s.suggestions) : "";
    if (more && s.suggestions.keep_resolution && (pendingAudio || s.audio)) alerts.push("尺を短くすると、音声ガイドの一部が動画に入らない場合があります。");
    if (color === COLORS.yellow && left != null && left >= 0 && left < TIGHT_MIB && !check?.startsWith("warn"))
        alerts.push("他のGPUアプリを閉じてからの実行をおすすめします。");
    return '<div class="h3vp-body" style="--h3vp-ink:' + color + '">'
        + '<div class="h3vp-head"><strong class="h3vp-s">' + esc(verdict) + '</strong><span>' + esc(tag) + '</span></div>'
        + '<div class="h3vp-desc">' + esc(description) + '</div>'
        + '<div class="h3vp-main"><span>必要VRAM <b>' + esc(gib(s.peak_mib)) + '</b></span><span>予算 ' + esc(gib(budget)) + '</span></div>'
        + (ratio == null ? "" : '<div class="h3vp-meter"><div style="width:' + ratio.toFixed(3) + '%"></div></div>')
        + '<div class="h3vp-spare">' + esc(delta) + '</div>'
        + item("RAM概算（ComfyUI）", gib(s.ram_estimate?.working_set_mib))
        + item(s.cpu_mode || budget == null || color === COLORS.red ? "経路" : "選択経路", route + "　·　Spectrum " + (s.spectrum_enabled ? "ON" : "OFF"))
        + (!s.cpu_mode && gpu?.length && state.gpuCount > 1 ? item("対象GPU", gpu[0] + "（" + state.gpuIndex + "番）") : "")
        + (alerts.length ? '<div class="h3vp-alerts">' + alerts.map(n => '<div>' + esc(n) + '</div>').join("") + '</div>' : "")
        + more + detailsHtml(s, notes) + environmentSheet(environment, s.cpu_mode || state.noCudaDevice, previous) + '</div>';
}

function renderPlan(plan, error, estimate, inputs, node, suggestions = null, stockEmbedding = false) {
    if (error) {
        state.lastColor = COLORS.red;
        return '<div class="h3vp-s" style="color:' + COLORS.red + '">' + esc(error) + '</div>';
    }
    const s = {
        width: plan.inputs.width, height: plan.inputs.height, frames: plan.layout.frame_count, steps: plan.sampling.steps,
        backend: plan.backend, spectrum_enabled: plan.spectrum_enabled, effective_sampler: plan.sampling.sampler,
        spark_estimate: plan.spark_estimate, kitchen_estimate: plan.kitchen_estimate, ram_estimate: plan.ram_estimate, suggestions,
        total_vram_mib: plan.total_vram_mib, user_headroom_mib: plan.user_headroom_mib,
        use_user_headroom: plan.inputs.use_user_headroom !== false, margin_mib: plan.estimation_margin_mib,
        peak_mib: plan.workflow_peak_mib, peak_is_lower_bound: plan.workflow_peak_is_lower_bound,
        peak_phase: peakPhaseOf(plan.phases), cpu_mode: state.noCudaDevice,
        model_outside: plan.model_range?.status === "OUTSIDE_MODEL_TRAINED_RANGE",
        mode: modeOf(plan.inputs.first_frame, plan.inputs.last_frame),
        uncounted: plan.inputs.video_decode ? [plan.inputs.video_decode] : [],
    };
    const alerts = [];
    const notes = ["キュー投入後に実行時の判定へ切り替わります。実行直前に空きVRAMを確認します。"];
    if (inputs?.audio_guide_linked) alerts.push("音声ガイド分は未反映です。キュー投入後に再計算します。30秒を超える音声は使えません。");
    if (inputs?.additional_lora_active) alerts.push(ADDITIONAL_LORA_NOTE);
    if (estimate) alerts.push("文字数からの概算です。キュー投入後にトークンを数えて判定します。");
    const migrated = node?.h3HeadroomMigrated;
    if (migrated) notes.push("旧ワークフローの余白を引き継ぎました。適用値は上記の「残す分」です。");
    return renderSummary(s, "実行前の概算", { status: plan.fit_status, estimatedTokens: estimate,
        pendingAudio: inputs?.audio_guide_linked, alerts, notes, stockEmbedding });
}

function renderBackend(result, unknownOrigin, replayed, additionalLora = false, stockEmbedding = false) {
    const s = result.summary;
    const tag = replayed ? "前回の判定・キャッシュ" : unknownOrigin ? "前回の判定・入力不明" :
        result.pre_run_reused ? "実行開始時の判定を再利用" : "実行時の判定";
    if (!s) {
        state.lastColor = result.level === "BLOCK" ? COLORS.red : COLORS.grey;
        return '<div class="h3vp-s" style="color:' + state.lastColor + '">' + esc(tag)
            + (result.level === "BLOCK" ? "・停止" : "") + '</div>詳細は PLAN_REPORT を確認してください。';
    }
    const alerts = [], notes = [];
    const c = result.pre_run;
    if (s.mode === "Ref2VA") {
        if (s.ref_size) notes.push(s.ref_size);
        alerts.push(s.ram_estimate?.reference_profile
            ? "参照を含む概算です。入力の保持と参照の整形に使う一時領域を考慮しています。"
            : "参照を含む概算です。Ref2VAは未較正です。物理RAMの概算には参照元のCPU入力を含み、リサイズなどの一時領域は含みません。");
        if (s.reference_w2 !== "enabled") {
            alerts.push("Qwen メモリ制御ノード（W2）の有効化を確認できません。VRAM予測の精度確認対象外で、実際の使用量と大きくずれる可能性があります。");
        }
        if (result.tokens) {
            const t = result.tokens;
            notes.push("参照画像 " + t.reference_images + "枚・参照動画 " + t.reference_videos
                + "本（24fps・無音）　Qwen 全体 " + t.total_conditioning_tokens + "トークン");
        }
    }
    const check = result.pre_run_verdict === "warn" && ["margin", "headroom"].includes(c?.verdict_reason)
        ? "warn_" + c.verdict_reason : result.pre_run_verdict;
    if (replayed) alerts.push("前回のキャッシュを使用しました。今回の空きVRAMは確認していません。");
    if (unknownOrigin) alerts.push("このページでは前回の入力を確認できません。");
    if (!replayed && result.pre_run_reused) alerts.push("同じ要求の開始時の確認結果です。空きVRAMは再確認していません。");
    if (check === "stop") alerts.push("他のGPUアプリを閉じてから、もう一度実行してください。");
    if (check === "nvml_unavailable_stop") alerts.push("GPUの空き容量を読み取れる状態で再試行してください。");
    if (check === "nvml_unavailable_warn") alerts.push("空きVRAMを取得できないまま続行します。");
    if (check?.startsWith("warn")) {
        alerts.push("実行直前の確認では警告付きで続行します。");
        if (result.self_test_separate ?? true) alerts.push("最終層の自己テストで別途停止することがあります。");
    }
    if (c?.nvml_free_mib != null && c.additional_mib != null) {
        const free = "確認時の空き " + size(c.nvml_free_mib) + " − 追加の概算 " + size(c.additional_mib) + " = " + size(c.after_prediction_mib);
        if (check === "stop") {
            alerts.push("確認時の空き " + size(c.nvml_free_mib) + "　追加で必要な量 " + size(c.additional_mib));
            notes.push(free);
        } else (check === "ok" ? notes : alerts).push(free);
        notes.push("誤差の見込み " + size(c.estimation_margin_mib) + " を引いた残り " + size(c.after_margin_mib) + "（設定した余白 " + size(c.headroom_mib) + "）");
    }
    const a = s.audio;
    if (a?.limit === "over") {
        alerts.push("入力 " + a.input_seconds_text + " 秒（" + a.input_samples.toLocaleString() + " サンプル） / 上限 "
            + a.max_seconds_text + " 秒（" + a.max_samples.toLocaleString() + " サンプル）");
        alerts.push("ファイルを読み、音声の処理・生成前に停止しました。");
        notes.push("サンプルレート " + a.rate.toLocaleString() + " Hz");
    } else if (a) {
        alerts.push("音声ガイド " + a.input_seconds_text + "秒 ・ 動画内 " + Number(a.used_seconds).toFixed(2) + "秒");
        if (a.support === "outside") alerts.push("音声の処理が15秒を超えています。長さだけでは停止しません。");
        notes.push("音声の処理は全長 " + Number(a.encoded_seconds).toFixed(2) + "秒分をVRAMに含めています。");
    }
    if (additionalLora) alerts.push(ADDITIONAL_LORA_NOTE);
    if (result.block) notes.push("停止の詳細　" + result.block);
    notes.push("入力を変更すると実行前の概算に戻ります。同じ名前のファイルの中身の差し替えは画面上では検知できません。");
    return renderSummary(s, tag, { status: result.fit_status, check, blocked: result.block || result.level === "BLOCK", alerts, notes, stockEmbedding,
        environment: result.environment, previous: replayed || unknownOrigin, liveCheck: c });
}

const ADVANCED_WIDGETS = new Set(["use_user_headroom", "user_headroom_mib", "allow_without_live_check"]);
// Keep API field names and serialized widget order stable. Only the canvas captions change.
const INPUT_LABELS = new Map(Object.entries({
    image: "画像", use_image: "選択した画像を使用", audio: "音声", use_audio: "選択した音声を使用",
    filename_prefix: "保存ファイル名の先頭", release_host_buffers: "保存時に一時メモリを解放", fps: "フレームレート",
}));
function labelControl(w, title) {
    if (!title) return;
    if (w.label !== title) w.label = title;
    if (w.type === "toggle" && w.options && !w.options.on && !w.options.off) {
        w.options.on = "ON";
        w.options.off = "OFF";
    }
}
function labelInputs(node) {
    if (!["H3FrameInput","H3AudioGuideInput",STREAM_DECODE_TYPE,"H3AdditionalLoRAStack"].includes(node.type)) return;
    for (const w of node.widgets ?? []) {
        const m = /^(lora|strength)_(\d+)$/.exec(w.name);
        labelControl(w, m ? (m[1] === "lora" ? "LoRA " : "強度 ") + m[2] : INPUT_LABELS.get(w.name));
    }
}
const PLAN_LABELS = new Map(Object.entries({
    aspect_ratio: "縦横比", resolution_scale: "解像度の倍率", portrait_mode: "縦向き",
    frames: "フレーム数", backend: "計算方式", spectrum_enabled: "Spectrum 高速化",
    normal_sampler: "サンプラー", normal_steps: "ステップ数",
    user_headroom_mib: "残しておく VRAM（MiB）", use_user_headroom: "VRAM の余白を確保",
    allow_without_live_check: "空き VRAM を取得できないときも続行",
    audio_guide_frame_idx: "音声の開始フレーム",
}));
const BASIC_ROWS = ["aspect_ratio","resolution_scale","portrait_mode","frames","backend","spectrum_enabled"];
const PORT_LABELS = new Map(Object.entries({
    first_frame: "先頭画像", last_frame: "末尾画像", audio_guide: "音声ガイド（任意）", reference_pack: "参照パック（Ref2VA）",
    WIDTH: "幅", HEIGHT: "高さ", FRAMES: "フレーム数", FIRST_FRAME: "先頭画像",
    LAST_FRAME: "末尾画像", EXECUTION_PLAN: "実行プラン", PLAN_REPORT: "判定レポート",
    STEPS: "ステップ数", AUDIO_GUIDE: "音声ガイド", SPECTRUM_ENABLED: "Spectrum 高速化",
}));
const compactNodes = new WeakSet();
function layoutPlanner(node) {
    const list = node.widgets ?? [];
    for (const slot of [...(node.inputs ?? []), ...(node.outputs ?? [])]) {
        const label = PORT_LABELS.get(slot.name);
        if (label && (!slot.label || slot.label === slot.name)) slot.label = label;
    }
    for (const w of list) labelControl(w, PLAN_LABELS.get(w.name));
    // Position the basic controls below the input pins, including the optional Ref2VA pack.
    // Width is used by LiteGraph for hit testing as well as drawing. Never move pins.
    const lg = globalThis.LiteGraph;
    const width = node.size?.[0];
    const use = lg && !lg.vueNodesMode && width >= 470 && typeof node.arrange === "function"
        && [3,4].includes(node.inputs?.filter(i=>!i.widget).length) && node.outputs?.length === 10
        && BASIC_ROWS.every((n,i)=>list[i]?.name===n && !list[i].hidden && !list[i].connectionSuppressed)
        && node.outputs.every(o => o.renderingLabel == null || o.renderingLabel.length < 18)
        && lg.NODE_SLOT_HEIGHT === 20 && lg.NODE_WIDGET_HEIGHT === 20
        && (lg.NODE_WIDGET_GAP ?? 4) >= 4;
    if (use) {
        compactNodes.add(node);
        node.widgets_start_y = 10 + 20 * node.inputs.filter(i=>!i.widget).length;
        for (const w of list.slice(0,6)) if (w.width !== width - 165) w.width = width - 165;
    } else if (compactNodes.has(node)) {
        compactNodes.delete(node);
        node.widgets_start_y = undefined;
        for (const w of list) if (BASIC_ROWS.includes(w.name)) w.width = undefined;
    }
}
function arrangeWidgets(node, audioActive = false) {
    let changed = false;
    const advanced = node.properties?.h3_show_advanced === true;
    for (const w of node.widgets ?? []) {
        const hidden = ["allow_uncalibrated", "vram_profile"].includes(w.name)
            || (ADVANCED_WIDGETS.has(w.name) && !advanced)
            || (w.name === "audio_guide_frame_idx" && !audioActive);
        if (ADVANCED_WIDGETS.has(w.name) || ["allow_uncalibrated", "vram_profile", "audio_guide_frame_idx"].includes(w.name)) {
            if (Boolean(w.hidden) !== hidden) { w.hidden = hidden; changed = true; }
        }
    }
    layoutPlanner(node);
    const number = node.widgets?.find((w) => w.name === "user_headroom_mib");
    const used = widgetValue(node, "use_user_headroom", true) !== false;
    if (number && number.disabled !== !used) { number.disabled = !used; changed = true; }
    if (node.h3AdvancedButton) {
        node.h3AdvancedButton.textContent = advanced ? "詳細設定を閉じる" : "詳細設定を開く";
        node.h3AdvancedButton.setAttribute("aria-expanded", String(advanced));
    }
    if (changed) {
        node.setSize?.([node.size[0], node.computeSize?.()[1] ?? node.size[1]]);
        node.setDirtyCanvas?.(true, true);
    }
}

// the node body itself in the colour of the level (title and background), the node's own colours kept to restore when there is no level
const NODE_TINTS = { UNKNOWN: { color: "#48535b", bgcolor: "#253038" }, FIT: { color: "#2f6b3a", bgcolor: "#1e3a24" }, WARNING: { color: "#7a6420", bgcolor: "#3d3416" }, BLOCK: { color: "#8a2e28", bgcolor: "#43201d" } };
const COLOR_LEVELS = { [COLORS.grey]: "UNKNOWN", [COLORS.green]: "FIT", [COLORS.yellow]: "WARNING", [COLORS.red]: "BLOCK" };

function tintNode(node, levelName) {
    if (node.h3OwnColors === undefined) node.h3OwnColors = { color: node.color, bgcolor: node.bgcolor };
    const tint = NODE_TINTS[levelName] ?? node.h3OwnColors;
    if (node.color !== tint.color || node.bgcolor !== tint.bgcolor) {
        node.color = tint.color;
        node.bgcolor = tint.bgcolor;
        node.setDirtyCanvas?.(true, true);
    }
}

// The model-side widget is downstream of the planner; it is not an input to
// its VRAM formula.  Keep the estimate unchanged and show this limitation
// whenever a connected consumer explicitly uses the stock embedding.
function usesStockEmbedding(planner, snapshot) {
    if (planner?.id === null || planner?.id === undefined) return false;
    const graph = graphForDisplay(snapshot);
    return Object.values(graph ?? {}).some((node) => {
        if (node.class_type !== 'H3SamplingBackendApply') return false;
        const link = node.inputs?.execution_plan, value = node.inputs?.embed_chunk_rows;
        return isApiLink(link) && String(link[0]) === String(planner.id)
            && value !== null && value !== undefined && value !== '' && Number(value) === 0;
    });
}

const ADDITIONAL_LORA_NOTE = "追加LoRAによるVRAMの増減は概算に含まれていません。";
function additionalLorasInUse(planner, snapshot) {
    const graph = graphForDisplay(snapshot);
    const seen = new Set();
    const stack = Object.entries(graph ?? {}).filter(([, n]) => n.class_type === 'H3SamplingBackendApply'
        && isApiLink(n.inputs?.execution_plan) && String(n.inputs.execution_plan[0]) === String(planner.id)).map(([id]) => id);
    while (stack.length) {
        const id = stack.pop(), node = graph[id];
        if (!node || seen.has(id)) continue;
        seen.add(id);
        if (node.class_type === 'H3AdditionalLoRAStack') {
            for (let i = 1; i <= 10; i++) {
                const suffix = String(i).padStart(2, '0');
                const name = node.inputs?.[`lora_${suffix}`], strength = node.inputs?.[`strength_${suffix}`];
                if (![null, undefined, '', '(なし)'].includes(name) && strength !== null && strength !== undefined && Number(strength) !== 0) return true;
            }
        }
        for (const value of Object.values(node.inputs ?? {})) if (isApiLink(value)) stack.push(String(value[0]));
    }
    return false;
}

function render(node, snapshot = { fingerprints: new Map() }) {
    const root = node.h3PlanRoot;
    if (!root) return;
    let html, inputs;
    let levelName = null;
    let stockEmbedding = false;
    if (!state.calibration) {
        html = state.calibrationError ? "概算データを読み込めませんでした。 " + esc(state.calibrationError) : "概算データを読み込み中…";
        levelName = "UNKNOWN";
    } else {
        try {
            inputs = planInputs(node, snapshot);
            stockEmbedding = usesStockEmbedding(node, snapshot);
            if (inputInUse(node, "reference_pack", snapshot)) {
                // Client-side widgets cannot tell us the resulting tensor shapes, duration or tokens.
                levelName = "WARNING";
                html = '<div class="h3vp-s" style="color:' + COLORS.yellow + '">Ref2VA・判定待ち（未較正）</div>'
                    + inputs.width + " × " + inputs.height + "　" + inputs.frames + "f<br>"
                    + "参照素材の枚数・サイズ・長さは未計上です。キュー実行時に実データからトークン数と行数を計算し、VRAMを判定します。";
            } else {
                const { plan, estimate, suggestions } = planForDisplay(node, inputs);
                state.lastColor = null;
                html = renderPlan(plan, null, estimate, inputs, node, suggestions, stockEmbedding);
                levelName = COLOR_LEVELS[state.lastColor] ?? null;
            }
        } catch (e) {
            html = renderPlan(null, `入力が不正です: ${e.message}`);
            levelName = "BLOCK";
        }
    }
    if (node.h3Backend) {
        // the backend's result is shown only while what it depends on is what was queued (the fingerprint at the queue); a result whose queue this page did not see
        // is shown as the previous run's until anything changes
        const now = fingerprintOf(node, snapshot);
        const known = node.h3BackendFp !== null && node.h3BackendFp !== undefined;
        if (now !== null && (known ? node.h3BackendFp === now : node.h3BackendSeen === now)) {
            state.lastColor = null;
            html = renderBackend(node.h3Backend, !known, Boolean(node.h3BackendReplayed), inputs?.additional_lora_active, stockEmbedding);      // the backend summary replaces the estimate (one screen)
            levelName = COLOR_LEVELS[state.lastColor] ?? node.h3Backend.level ?? levelName;
        } else node.h3Backend = null;
    }

    arrangeWidgets(node, Boolean(inputs?.audio_guide_linked));
    tintNode(node, levelName);
    if (html !== node.h3PlanHtml) {
        node.h3PlanHtml = html;
        const panels = [".h3vp-details", ".h3vp-environment"].map(selector => {
            const panel = root.querySelector?.(selector);
            const active = panel && [ "summary", ".h3vp-recheck" ].find(q => panel.querySelector?.(q) === document.activeElement);
            return { selector, open: panel?.open, active };
        });
        const offset = root.scrollTop;
        root.innerHTML = html;
        for (const { selector, open, active } of panels) {
            const panel = root.querySelector?.(selector);
            if (panel && open) panel.open = true;
            if (active) panel?.querySelector?.(active)?.focus?.({ preventScroll: true });
        }
        root.scrollTop = panels.some(p => p.open) ? offset : 0;
    }
}

function renderDisplays() {
    const snapshot = { fingerprints: new Map() };
    for (const node of app.graph?._nodes ?? []) {
        if (node.type === PLANNER_TYPE) render(node, snapshot);
        else if (node.type === REPORT_TYPE) renderReportHead(node, snapshot);
    }
}

// which classes are output nodes (ComfyUI runs them and what they need): /object_info output_node, read once
async function loadOutputClasses() {
    try {
        const info = await (await api.fetchApi("/object_info")).json();
        state.outputClasses = new Set(Object.entries(info).filter(([, d]) => d && d.output_node).map(([name]) => name));
    } catch (e) { /* the known list of vram_plan_core.js stays */ }
}

async function loadCalibration() {
    try {
        const response = await api.fetchApi("/h3_sampling_planner/vram_calibration");
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        state.calibration = await response.json();
    } catch (e) {
        state.calibrationError = String(e);
    }
}

async function loadTotalVram() {
    try {
        const response = await api.fetchApi("/system_stats");
        const stats = await response.json();
        if (stats?.devices?.[0]?.type === "cpu") {
            // ComfyUI runs on the CPU: the system RAM it reports as vram_total is not VRAM, and the plan is not evaluated against a GPU it does not use
            state.totalVramMib = null;
            state.noCudaDevice = true;
            state.totalVramNote = "GPU VRAM: UNKNOWN / NO CUDA DEVICE";
            return;
        }
        const bytes = Number(stats?.devices?.[0]?.vram_total);
        if (Number.isFinite(bytes) && bytes > 0) {
            state.totalVramMib = Math.floor(bytes / (1024 * 1024));
            state.totalVramNote = "/system_stats";
            // the GPU ComfyUI uses (/system_stats lists only that device), named so that a machine with several GPUs shows which one the plan is for
            const plainName = String(stats?.devices?.[0]?.name ?? "").replace(/\s+:\s+[^:]*$/, "").replace(/^cuda:\d+\s+/, "").trim();
            state.gpu = plainName ? [plainName] : null;
            // the numbers of nvidia-smi and the PCI bus (two GPUs of the same model are told apart); the name above stays when the route cannot answer
            try {
                const gpu = await (await api.fetchApi("/h3_sampling_planner/gpu")).json();
                const g = gpu?.identity;
                if (g) {
                    state.gpu = [g.name, `nvidia-smi の ${g.nvml_index} 番(${g.device_count} 枚中)・PCI ${g.pci_bus_id}`];
                    state.gpuCount = g.device_count;
                    state.gpuIndex = g.nvml_index;
                }
            } catch (e) { /* the name from /system_stats stays */ }
        } else state.totalVramNote = "/system_stats に vram_total なし";
    } catch (e) {
        state.totalVramNote = `読み取り失敗: ${e}`;
    }
}

function ensureStyles() {
    if (document.getElementById("h3vp-style")) return;
    const style = document.createElement("style");
    style.id = "h3vp-style";
    style.textContent = `
        .h3vp { box-sizing:border-box; width:100%; height:${DISPLAY_HEIGHT}px; overflow:auto; overscroll-behavior:contain; padding:11px 14px; color:#ecf2f4; background:#192125; border:1px solid #43545a; border-radius:8px; font:13px/1.45 system-ui,"Yu Gothic UI",sans-serif; font-variant-numeric:tabular-nums; pointer-events:auto; overflow-wrap:anywhere; }
        .h3vp-controls { height:28px; display:flex; align-items:center; }
        .h3vp-controls button, .h3vp-recheck { cursor:pointer; border:1px solid #58665a; border-radius:4px; background:#222b25; color:#e8e8e8; padding:3px 9px; font:12px system-ui,sans-serif; }
        .h3vp-recheck { margin:8px 0; }
        .h3vp-recheck:disabled { opacity:.6; cursor:default; }
        .h3vp-check { margin:5px 0; border-top:1px solid #35444a; padding-top:4px; }
        .h3vp-head, .h3vp-item, .h3vp-main { display:flex; gap:2px 8px; flex-wrap:wrap; align-items:baseline; justify-content:space-between; }
        .h3vp-s { font-size:17px; color:var(--h3vp-ink); font-weight:700; }
        .h3vp-desc, .h3vp-head span, .h3vp-main, .h3vp-item span, .h3vp-details p, .h3vp-sub, .h3vp-suggestions span { color:#b9c8d0; }
        .h3vp-desc { margin:2px 0 8px; }
        .h3vp-main b { margin-left:4px; font-size:21px; font-weight:700; color:#f2f7fb; }
        .h3vp-meter { background:#37454b; height:6px; border-radius:5px; overflow:hidden; margin:3px 0; }
        .h3vp-meter div { background:var(--h3vp-ink); height:100%; }
        .h3vp-spare { margin-bottom:6px; font-weight:600; color:var(--h3vp-ink); }
        .h3vp-item { padding:2px 0; }
        .h3vp-item strong { font-weight:600; }
        .h3vp-alerts, .h3vp-suggestions { margin-top:6px; padding:5px 9px; border-left:3px solid #ffcf83; background:#282923; color:#ffda94; border-radius:3px; }
        .h3vp-alerts div + div { margin-top:3px; }
        .h3vp-suggestions { color:#eef5f6; background:#233136; border-color:#83d8c6; }
        .h3vp-sub { font-size:12px; text-align:right; }
        .h3vp details { margin-top:8px; border-top:1px solid #35444a; padding-top:7px; }
        .h3vp summary { display:list-item; cursor:pointer; color:#9be0d3; font-weight:600; }
        .h3vp summary:focus-visible, .h3vp-recheck:focus-visible { outline:2px solid #9be0d3; outline-offset:2px; }
        .h3vp details[open] summary { margin-bottom:5px; }
        .h3vp details p { margin:6px 0; color:#b9c8d0; font-size:12px; }
    `;
    document.head.appendChild(style);
}

function arrangeStreamWidgets(node) {
    const details = node.properties?.h3_show_output_details === true;
    let changed = false;
    for (const w of node.widgets ?? []) {
        if (!["fps", "release_host_buffers"].includes(w.name)) continue;
        if (Boolean(w.hidden) === details) { w.hidden = !details; changed = true; }
    }
    if (node.h3OutputDetailsButton) {
        node.h3OutputDetailsButton.textContent = details ? "出力の詳細設定を閉じる" : "出力の詳細設定を開く";
        node.h3OutputDetailsButton.setAttribute("aria-expanded", String(details));
    }
    if (changed) {
        node.setSize?.([node.size[0], node.computeSize?.()[1] ?? node.size[1]]);
        node.setDirtyCanvas?.(true, true);
    }
}

function installStreamControls(nodeType) {
    const original = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
        original?.apply(this, arguments);
        ensureStyles();
        const controls = document.createElement("div");
        controls.className = "h3vp-controls";
        const button = document.createElement("button");
        button.type = "button";

        button.onclick = () => {
            this.properties ??= {};
            this.properties.h3_show_output_details = this.properties.h3_show_output_details !== true;
            arrangeStreamWidgets(this);
        };
        controls.appendChild(button);
        this.h3OutputDetailsButton = button;
        this.addDOMWidget("h3_output_controls", "div", controls, {
            serialize: false, hideOnZoom: false, margin: 0, hideInPanel: true,
            getMinHeight: () => 28, getMaxHeight: () => 28, getHeight: () => 28,
        });
        arrangeStreamWidgets(this);
    };
    const configured = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
        const result = configured?.apply(this, arguments);
        arrangeStreamWidgets(this);
        return result;
    };
}

app.registerExtension({
    name: "H3.SamplingPlanDisplay",
    nodeCreated(node) { labelInputs(node); },
    loadedGraphNode(node) { labelInputs(node); },
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name === STREAM_DECODE_TYPE) { installStreamControls(nodeType); return; }
        if (nodeData?.name !== PLANNER_TYPE) return;
        const previousResize = nodeType.prototype.onResize;
        nodeType.prototype.onResize = function (...args) {
            const result = previousResize?.apply(this, args);
            layoutPlanner(this);
            return result;
        };
        const original = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            original?.apply(this, arguments);
            ensureStyles();
            this.setSize([Math.max(this.size[0], 480), Math.max(this.size[1], 560)]);
            const root = document.createElement("div");
            root.className = "h3vp";
            root.textContent = "VRAMを概算しています…";
            root.addEventListener("click", event => {
                if (!event.target?.closest?.(".h3vp-recheck")) return;
                event.stopPropagation();
                void requestRecheck();
            });
            root.addEventListener("wheel", event => {
                if (root.scrollHeight > root.clientHeight) event.stopPropagation();
            }, { passive: true });
            this.h3PlanRoot = root;
            // the result of a run is taken from the "executed" event with its prompt id (hookQueue), so that it is tied to the inputs of its own queue
            this.addDOMWidget("vram_plan_status", "div", root, {
                // The parameter panel writes its own width back to the widget. Keep
                // this read-only display on the canvas to avoid shrinking it there.
                serialize: false, hideOnZoom: false, margin: 0, hideInPanel: true,
                getMinHeight: () => DISPLAY_HEIGHT, getMaxHeight: () => DISPLAY_HEIGHT, getHeight: () => DISPLAY_HEIGHT,
            });
            const controls = document.createElement("div");
            controls.className = "h3vp-controls";
            const button = document.createElement("button");
            button.type = "button";

            button.onclick = () => {
                this.properties ??= {};
                this.properties.h3_show_advanced = this.properties.h3_show_advanced !== true;
                render(this);
            };
            controls.appendChild(button);
            this.h3AdvancedButton = button;
            this.addDOMWidget("h3_plan_controls", "div", controls, {
                serialize: false, hideOnZoom: false, margin: 0, hideInPanel: true,
                getMinHeight: () => 28, getMaxHeight: () => 28, getHeight: () => 28,
            });
            arrangeWidgets(this);
        };
    },
    async setup() {
        loadOutputClasses();
        hookQueue();
        loadCalibration();
        loadTotalVram();
        setInterval(renderDisplays, 200);
    },
});
