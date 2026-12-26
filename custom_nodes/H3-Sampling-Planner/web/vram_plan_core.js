// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 katari and contributors
// Mirror runtime/vram_plan.py with the same calibration data. Keep this
// module independent of ComfyUI and the DOM for Node.js parity tests.
// The browser estimates tokens. The backend tokenizes the prompt,
// computes the plan signature and makes the final budget decision.
// H3 ordered Spark, 56 x 128, n_tok=0. Keep byte arithmetic in sync with spark_estimate.py.
export function sparkEstimate(cal, rows, spectrumEnabled, kitchen1Mib, kitchen2Mib, historySlots = 0) {
    const cfg = cal.spark_estimate;
    if (!Number.isSafeInteger(rows) || rows < 0 || !Number.isInteger(historySlots) || historySlots < 0 || historySlots > 64)
        throw new Error("Invalid Spark row count or Spectrum history size");
    if (!spectrumEnabled) historySlots = 0;
    const ceil = Math.ceil, eligible = rows >= cfg.min_tokens;
    const unit = rows * 5376 * 2, attention = rows * 7168 * 2;
    const n = ceil(rows / 64), padded = n * 64, pools = ceil(n / 64) * 64;
    const slots = (count, widths) => widths.reduce((sum, width) => sum + ceil(count * width / 128) * 128, 0);
    const routing = h => slots(h * n, [2*n, 4, 256, 4, 4, 4*ceil(n/32)]);
    const main = h => slots(h, [128*rows, 4*rows, 128*padded, 8*padded, 128*padded,
        512, 128*pools, 4*pools, 256*pools, 4*n, 128*n, 4*n,
        512, 512*n, 128*pools, 8*pools, 128*pools]);
    const scratch = h => slots(h, [512*(pools+3)]);
    const ws = main(56) + scratch(56) + routing(56), stage = 56*padded*264;
    const compact = main(14) + Math.max(scratch(14), routing(7));
    let levels = 0;
    for (let blocks = n; blocks > 16; blocks = ceil(blocks / 2)) levels++;
    const extraPass = Math.max(0, Math.floor((levels - 1) / 4) - 1);
    const deep = extraPass && eligible ? cfg.deep_sort_mib * 16 ** (extraPass - 1) : 0;
    const spectrum = spectrumEnabled ? ceil(rows * cfg.spectrum_per_1k / 1000) : 0;
    const history = ceil(unit * historySlots / 1048576);
    const residual = cfg.stock_base + ceil(rows * cfg.stock_per_1k / 1000) + deep;
    const live = eligible ? 2*unit + ws + stage : 0;
    const spark = eligible ? ceil(live / 1048576) + residual : 0;
    const stock = {step1: Math.max(kitchen1Mib, spark), step2_n: Math.max(kitchen2Mib, spark) + spectrum + history,
        live_bytes: live, residual_mib: eligible ? residual : 0};
    const tile = cal.spark_tiles;
    function split(spill) {
        const host = spill && eligible ? 3 * attention / 4 : 0;
        const bytes = eligible ? unit + attention - host + compact : 0;
        const base = eligible ? tile.base_mib + ceil(rows * tile.per_1k / 1000) : 0;
        const later = eligible ? tile.later_mib + ceil(rows * tile.later_per_1k / 1000) : 0;
        const initial = ceil(bytes / 1048576) + base + spectrum;
        return {step1: eligible ? initial : stock.step1, step2_n: eligible ? initial + later + history : stock.step2_n,
            live_bytes: bytes, residual_mib: base, later_growth_mib: later,
            host_pinned_bytes: host, host_pinned_mib: ceil(host / 1048576)};
    }
    return {version: cfg.version, active: "stock", rows, eligible, spectrum_enabled: Boolean(spectrumEnabled),
        blocks_64:n,hidden_bytes:unit,attention_bytes:attention,probe_mib:cfg.stock_base+tile.probe_reserved_mib,
        spectrum_mib: spectrum, history_slots: historySlots, history_mib: history,
        workspace_bytes: eligible ? ws : 0, staging_bytes: eligible ? stage : 0, compact_bytes: eligible ? compact : 0,
        deep_sort_mib: deep, stock, tile_version: tile.version, rows_gpu: split(false), host: split(true)};
}

function compareTiles(cal, rec, phases, n, lay) {
    rec.row_parts={text:lay.text_rows_estimate-lay.image_tok,image:lay.image_tok,video:lay.video_rows,
                   keyframes:lay.keyframe_rows,audio:lay.audio_rows,guide:lay.cond_audio_rows || 0};
    if (Object.values(rec.row_parts).reduce((a,b)=>a+b,0)!==rec.rows || Math.min(...Object.values(rec.row_parts))<0)
        throw new Error("Inconsistent Spark packed row count");
    const cfg=cal.spark_tiles, shared={}, unknown=[];
    for (const [name,p] of Object.entries(phases)) {
        if (p.peak_mib == null) {
            if (p.status !== "covered_by_other_phase") unknown.push(name);
        } else if (name !== "step1" && name !== "step2_n") shared[name]=p.peak_mib;
    }
    let tail = rec.eligible && shared.video_decode_save != null ?
        cfg.tail_mib + (rec.spectrum_enabled ? cfg.tail_spectrum_mib : 0) : 0;
    if (tail) tail -= Math.min(cfg.tail_spectrum_mib, rec.phase_policy?.spectrum_tail_mib ?? 0);
    if (tail) shared.video_decode_save += tail;
    const supported = rec.eligible && rec.rows <= cfg.max_rows;
    const order = ["stock","rows_gpu","host"];
    for (const key of order) {
        const item = rec[key], extra = key === "stock" ? 0 : tail;
        const peaks = {step1:item.step1};
        if (n.normal_steps > 1) peaks.step2_n = item.step2_n;
        const sampling = Math.max(...Object.values(peaks));
        Object.assign(peaks,shared);
        if(key!=="stock") peaks.spark_probe=rec.probe_mib;
        if (tail) peaks.video_decode_save += extra - tail;
        const peak = Math.max(...Object.values(peaks));
        const phase = Object.keys(peaks).find(k => peaks[k] === peak);
        const required = peak + n.user_headroom_mib + cal.estimation_margin_mib;
        const remaining = n.total_vram_mib == null ? null : n.total_vram_mib - required;
        Object.assign(item, {sampling_peak_mib:sampling, workflow_peak_mib:peak, peak_phase:phase,
            tail_extra_mib:extra, required_mib:required, budget_left_mib:remaining,
            uncounted_phases:unknown,
            budget_status: key !== "stock" && !rec.eligible ? "DENSE" : key !== "stock" && !supported ? "UNSUPPORTED" : remaining !== null && remaining < 0 ? "SHORT" :
                unknown.length || remaining === null ? "UNKNOWN" : "WITHIN"});
    }
    const choices = supported && !unknown.length ? order : ["stock"];
    rec.active = choices.find(k => n.total_vram_mib == null || rec[k].required_mib <= n.total_vram_mib) ?? null;
    rec.basis = rec.active ?? choices.reduce((a,b) => rec[b].required_mib < rec[a].required_mib ? b : a);
    const chosen = rec[rec.basis];
    if(rec.basis!=="stock") phases.spark_probe={status:"estimated",peak_mib:rec.probe_mib,formula_id:"spark.hg4.probe",detail:"separate 2241-row stock vs HG4 preflight"};
    for (const k of ["step1","step2_n"]) {
        if (k === "step2_n" && n.normal_steps === 1)
            Object.assign(phases[k],{peak_mib:null,status:"covered_by_other_phase",detail:"single step"});
        else if (rec.basis !== "stock")
            Object.assign(phases[k],{peak_mib:chosen[k],formula_id:["spark",cfg.version,rec.basis,k].join("."),detail:"Spark "+rec.basis});
    }
    if (chosen.tail_extra_mib) {
        phases.video_decode_save.peak_mib += chosen.tail_extra_mib;
        phases.video_decode_save.spark_tail_mib = chosen.tail_extra_mib;
    }
}


export function ramHistorySlotsOf(graph, plannerId, enabled, steps) {
    if (!enabled) return 0;
    const counts = [];
    for (const node of Object.values(graph ?? {})) {
        if (node?.class_type !== "SpectrumApplyMiniMaxH3") continue;
        const inp = node.inputs ?? {}, link = inp.enabled;
        if (!Array.isArray(link) || String(link[0]) !== String(plannerId) || link[1] !== 9) continue;
        const size = Number.isInteger(inp.max_history) ? Math.max(0,Math.min(64,inp.max_history)) : 8;
        counts.push(inp.history_storage === "vram" ? 0 : size + 1);
    }
    return Math.min(steps, counts.length ? Math.max(...counts) : 5);
}

// Mirror runtime/kitchen_estimate.py, including the common workflow peak.
function compareKitchen(cal, lay, phases, n) {
    const rows = lay.rows_estimate;
    const order = ["stock", "rows_gpu", "host"];
    const total = n.total_vram_mib, inner = 56 * 128;
    const output = rows * inner * 2;
    const tile = rows > 1024 ? 128 : 64;
    const qb = Math.ceil(rows / 128), kb = Math.ceil(rows / tile);
    const norm = rows * 5376 * 2;
    const packed = inner * (2 * rows + kb * tile) + 56 * 4 * (32 * qb + 4 * kb + 128);
    const quantize_bytes = norm + 3 * output + packed + 56 * 4;
    const reorder_bytes = norm + packed + 2 * output, project_bytes = 2 * norm + output;
    const grouped_bytes = inner / 2 * (2 * rows + Math.min(4096, rows) * 5);
    const extra_bytes = Math.max(quantize_bytes, reorder_bytes, project_bytes) - grouped_bytes;
    const stock_workspace = {quantize_bytes, reorder_bytes, project_bytes, grouped_bytes, extra_bytes};
    const extra = {stock: extra_bytes, rows_gpu: output, host: 0};
    const other = Math.max(0, ...Object.entries(phases).filter(([k]) => !["step1", "step2_n"].includes(k))
        .map(([,p]) => p.peak_mib ?? 0));
    const history_mib = n.spectrum_enabled ? Math.ceil(rows * 5376 * 2 * n.spectrum_history_slots / 1048576) : 0;
    const rec = {version: 2, rows, history_mib, stock_workspace};
    for (const path of order) {
        const extra_mib = Math.ceil(extra[path] / 1048576);
        let a = phases.step1.peak_mib, b = phases.step2_n.peak_mib;
        const frame = frameProfile(cal, n);
        if (path === "stock" && frame && n.frames <= cal.kitchen_low_rows.grouped_max_frames) {
            const grid = cal.kitchen_low_rows.pool_grid_mib;
            const base = Math.ceil((frame.stock_base + frame.stock_per_1k * rows / 1000) / grid) * grid;
            a = Math.min(a, base);
            b = Math.min(b, base);
            rec.stock_base_mib = {step1:a, step2_n:b};
        }
        let step1 = a + extra_mib, step2_n = b + extra_mib + history_mib;
        const live = cal.kitchen_stock_live;
        const extent = cal.kitchen_stock_extent;
        // Preview has no decoded audio guide. The backend uses the actual
        // conditioning rows and validates the release path after enqueue.
        if (path === "stock" && live && cal.kitchen_pool_reuse
            && cal.kitchen_low_rows && !n.reference && !n.spectrum_enabled && !n.spectrum_history_slots
            && n.normal_steps === 20 && n.normal_sampler === "res_multistep"
            && n.video_decode_is_stream && n.final_layer_pregate && (!lay.keyframes || frame)
            && !n.audio_guide && lay.frame_count <= live.max_frames
            && (rows <= live.max_rows || (extent && lay.latent_w * lay.latent_h <= extent.max_frame_rows))) {
            const grid = cal.kitchen_low_rows.pool_grid_mib;
            const residual_bytes = norm, rope_bytes = rows * (96 * 4 + 48 * 4 * 2);
            const attention_bytes = Math.max(quantize_bytes, reorder_bytes, project_bytes);
            const latent_bytes = 4 * (24 * 2 * 2 * lay.video_rows + 32 * lay.audio_rows);
            const conditioning_bytes = 5120 * 2 * lay.text_rows_estimate + 384 * lay.keyframe_rows;
            const common = attention_bytes + residual_bytes + rope_bytes + conditioning_bytes;
            const allowance_mib = live.fixed_mib + live.pool_pages * grid;
            const peak = i => allowance_mib + grid * Math.ceil((common + live.latent_equivalents[i] * latent_bytes) / (grid * 1048576));
            rec.stock_live = {version:live.version, attention_bytes, residual_bytes, rope_bytes, latent_bytes,
                conditioning_bytes, allowance_mib, step1:peak(0), step2_n:peak(1), prior_sampling_mib:Math.max(step1,step2_n)};
            if (rows > live.max_rows) rec.stock_live.extrapolated = true;
            step1 = Math.min(step1, rec.stock_live.step1);
            step2_n = Math.min(step2_n, rec.stock_live.step2_n);
            rec.stock_base_mib = {step1:step1-extra_mib, step2_n:step2_n-extra_mib};
        }
        if (path !== "stock" && rec.stock_live?.extrapolated && extent?.tiled_guard_mib != null && !lay.keyframes && !n.audio_guide) {
            const l = rec.stock_live, grid = cal.kitchen_low_rows.pool_grid_mib;
            const heads = 28, width = inner / 2, chunk = Math.min(rows, 4096);
            const carrier = width * (rows + 128 * kb) + 4 * heads * (4 * kb + 128);
            const scratch = width * 7 * chunk + 4 * heads * 32 * Math.ceil(chunk / 128);
            const common = carrier + scratch + extra[path] + l.residual_bytes + l.rope_bytes + l.conditioning_bytes;
            const key = modelKey(cal, ROUTE_ALL_KITCHEN, "step2_n");
            const floor = Math.ceil(quadraticPeakMib(cal, key, live.max_rows)) + extra_mib;
            const peak = i => {
                const bytes = common + live.latent_equivalents[i] * l.latent_bytes;
                const liveMiB = l.allowance_mib + grid * Math.ceil(bytes / (grid * 1048576));
                return Math.max(floor, liveMiB) + extent.tiled_guard_mib;
            };
            (rec.tiled_prior_mib ??= {})[path] = Math.max(step1,step2_n);
            step1 = Math.min(step1,peak(0));
            step2_n = Math.min(step2_n,peak(1));
        }
        const workflow_peak_mib = Math.max(other, step1, step2_n);
        const required_mib = workflow_peak_mib + n.user_headroom_mib + cal.estimation_margin_mib;
        rec[path] = {step1, step2_n, extra_mib, workflow_peak_mib, required_mib,
            host_pinned_bytes: path === "host" ? output : 0, budget_left_mib: total == null ? null : total - required_mib};
    }
    rec.active = order.find(k => total == null || rec[k].required_mib <= total) ?? null;
    rec.basis = rec.active ?? order.reduce((a,b) => rec[a].required_mib <= rec[b].required_mib ? a : b);
    if (rec.basis !== "host" || history_mib || rec.tiled_prior_mib?.[rec.basis]) {
        for (const k of ["step1", "step2_n"]) {
            phases[k] = {...phases[k], peak_mib:rec[rec.basis][k], detail:"Kitchen " + rec.basis,
                formula_id:"kitchen." + rec.version + "." + rec.basis + "." + k};
        }
    }
    return rec;
}

function ramEstimate(cal, rows, shown, spectrum_slots) {
    const cfg = cal.ram_estimate, est = shown.spark_estimate;
    const mode = est?.eligible ? est.basis : "kitchen";
    const spill_bytes = mode === "host" ? est.host.host_pinned_bytes : 0;
    const spill_page_bytes = Math.ceil(spill_bytes / 4096) * 4096;
    const mib = n => Math.ceil(n / 1048576);
    const tiledHost = (shown.kitchen_estimate?.basis ?? "host") === "host";
    const kitchen_buffer_mib = mode === "kitchen" && tiledHost ? mib(rows * 14336) : 0;
    const spectrum_mib = mib(rows * 10752 * spectrum_slots);
    const kc = shown.kitchen_estimate ? cfg.kitchen : null;
    const base_mib = cfg.base_mib + Math.ceil(rows * cfg.per_1k / 1000)
        + (kc ? kc.base_adjust_mib[shown.kitchen_estimate.basis] : 0);
    const working_set_mib = base_mib + kitchen_buffer_mib + mib(spill_page_bytes) + spectrum_mib;
    const sampling_mib = Math.max(shown.phases.step1?.peak_mib ?? 0, shown.phases.step2_n?.peak_mib ?? 0);
    const offset = kc ? Math.min(0, kc.private_intercept_mib + Math.ceil(rows * kc.private_per_1k_mib / 1000)) : cfg.private_offset_mib[mode];
    // Retain the regressor used for Private Bytes when the VRAM estimator changes.
    let privateSampling = sampling_mib;
    if (kc && shown.kitchen_estimate.basis === "stock" && shown.kitchen_estimate.stock_live)
        privateSampling = shown.kitchen_estimate.stock_live.prior_sampling_mib;
    if (kc) privateSampling = shown.kitchen_estimate.tiled_prior_mib?.[shown.kitchen_estimate.basis] ?? privateSampling;
    if (kc && shown.kitchen_estimate.low_rows) {
        const route = shown.kitchen_estimate;
        const key = modelKey(cal, ROUTE_ALL_KITCHEN, "step2_n");
        const low = cal.phase_models[key].measured_range.rows[0];
        privateSampling = Math.ceil(quadraticPeakMib(cal, key, Math.max(low, rows)))
            + route[route.basis].extra_mib + route.history_mib;
    }
    if (mode === "stock" && est?.low_rows) privateSampling = Math.max(privateSampling, est.low_rows.private_floor_mib);
    const private_mib = sampling_mib ? working_set_mib - mib(spill_page_bytes) + Math.max(0, privateSampling + offset) : null;
    return {version:(kc || cfg).version,mode,rows,base_mib,working_set_mib,private_mib,sampling_mib,
            spectrum_slots,spectrum_mib,spill_bytes,spill_mib:mib(spill_bytes),spill_page_bytes,
            spill_allocator_mib:mib(spill_page_bytes),kitchen_buffer_mib,step1_free_check_mib:12288+(tiledHost ? mib(rows*35840) : 0)};
}


function frameProfile(cal, n) {
    return cal.kitchen_pool_reuse && cal.kitchen_low_rows && (n.first_frame || n.last_frame)
        && !n.reference && !n.audio_guide && !n.spectrum_enabled && n.normal_steps === 20
        && n.normal_sampler === "res_multistep" && n.video_decode_is_stream
        && n.final_layer_pregate && n.text_vision_boundary.frame_w2 === true ? cal.frame_phases : null;
}

// Keep the storage signal and phase arithmetic in sync with _ram_phases.
function ramPhases(cal, n, lay, shown, ram) {
    const cfg = cal.ram_phases, storage = cal.ram_storage;
    const frame = storage === "disk" && frameProfile(cal, n);
    if (!cfg || !["disk","auto","resident"].includes(storage) || !cal.kitchen_pool_reuse ||
        n.normal_steps !== 20 || !n.video_decode_is_stream || n.audio_guide ||
        ((n.first_frame || n.last_frame) && !frame) || n.spectrum_history_slots || !ram.sampling_mib) return ram;
    const spark = shown.spark_estimate, kitchen = shown.kitchen_estimate;
    if (!spark && !kitchen) return ram;
    const rows = lay.rows_estimate, scale = rate => Math.ceil(rows * rate / 1000);
    const mib = bytes => Math.ceil(bytes / 1048576);
    const disk = storage === "disk", a = cfg.prepare;
    let ready = (disk ? a.disk_ws : a.ram_ws) + scale(a.per_1k);
    let extra = disk ? a.disk_private : a.ram_private;
    const common = cal.ram_estimate;
    let base = common.base_mib + scale(common.per_1k), dynamic;
    if (kitchen) {
        const mode = kitchen.basis, c = cfg.kitchen;
        base += common.kitchen.base_adjust_mib[mode];
        dynamic = c.private_base + scale(c.private_per_1k) + c.route_extra[mode] + kitchen[mode].extra_mib;
        if (rows > c.curve_start) {
            const live = mode === "stock" && kitchen.stock_live;
            dynamic = Math.max(dynamic, live ? live.prior_sampling_mib : (kitchen.tiled_prior_mib?.[mode] ?? ram.sampling_mib));
        }
    } else if (!spark.eligible) {
        const c = cfg.dense;
        base += c.base_adjust;
        dynamic = c.private_base + scale(c.private_per_1k);
    } else {
        const c = cfg.spark, path = spark[spark.basis];
        base += disk ? c.disk_adjust : c.ram_adjust;
        if (n.spectrum_enabled) base += c.spectrum_adjust;
        dynamic = mib(path.live_bytes) + path.residual_mib + (path.later_growth_mib ?? 0);
        dynamic += Math.min(c.private_limit, c.private_base + scale(c.private_per_1k));
        if (n.spectrum_enabled) dynamic += c.spectrum_private;
    }
    if (frame) {
        // Before queued execution assume one canvas-sized RGB float input per image.
        const canvas = n.width * n.height * 3 * 4 * lay.keyframes;
        const observed = cal.frame_input_bytes;
        const known = Number.isSafeInteger(observed) && observed > 0;
        const inputs = mib(known ? observed : canvas);
        ram = {...ram, frame_input_bytes:known ? observed : null, frame_input_mib:inputs,
               frame_canvas_mib:mib(canvas), frame_profile:frame.version};
        ready += inputs + mib(canvas) + frame.prepare_ws;
        extra += Math.ceil(Math.max(0, lay.total_conditioning_tokens - frame.prepare_token_anchor) * frame.prepare_private_per_1k / 1000);
        base += inputs + frame.sampling_ws + 2 * mib(canvas);
        dynamic += frame.sampling_private;
    }
    const spill = ram.spill_allocator_mib, hist = ram.spectrum_mib;
    const first = ram.spectrum_slots ? mib(rows * 10752) : 0;
    const growth = cfg.step_growth, ws = base + ram.kitchen_buffer_mib + spill;
    const pb = ws - spill + dynamic;
    const point = (working_set_mib, private_mib) => ({working_set_mib, private_mib});
    const phases = {
        prepare: point(ready, ready + extra),
        step1: point(ws + first - growth.resident, pb + first - Math.min(growth.limit, scale(growth.private_per_1k))),
        step2_n: point(ws + hist, pb + hist)
    };
    // PreGate and encoding run sequentially. Only the commit estimate changes.
    const gateBase = a.pregate_private_base_mib, grid = cal.kitchen_low_rows?.pool_grid_mib;
    if (disk && n.final_layer_pregate && gateBase && grid) {
        const tests = cal.phase_models[SELF_TEST_PHASE].test_rows_after_request;
        const largest = Math.max(lay.video_rows, ...tests);
        const gatePB = gateBase + Math.ceil(selfTestNeedMib(cal, largest) / grid) * grid;
        phases.prepare.private_mib = Math.max(phases.prepare.private_mib, gatePB);
    }
    return {...ram, version:cfg.version, storage, phases, base_mib:base,
        working_set_mib:Math.max(...Object.values(phases).map(p => p.working_set_mib)),
        private_mib:Math.max(...Object.values(phases).map(p => p.private_mib))};
}

export function spectrumHistorySlotsOf(graph, plannerId, enabled, steps) {
    if (!enabled) return { slots: 0, note: "Spectrum OFF; no history buffers" };
    if (!graph || typeof graph !== "object") return { slots: 0, note: "Spectrum history graph unavailable; assumed system RAM" };
    const matches = []; let unresolved = false;
    for (const node of Object.values(graph)) {
        if (!node || node.class_type !== "SpectrumApplyMiniMaxH3") continue;
        const inp = node.inputs ?? {}, link = inp.enabled;
        if (!Array.isArray(link) || String(link[0]) !== String(plannerId) || Number(link[1]) !== 9) continue;
        const storage = inp.history_storage ?? "system_ram", raw = inp.max_history ?? 8;
        if (Array.isArray(storage) || (typeof raw !== "number" && !Number.isInteger(Number(raw)))) { unresolved = true; continue; }
        if (storage === "vram") matches.push(Math.min(64, Math.max(0, Math.trunc(Number(raw))), Math.max(0, Math.trunc(steps) - 1)));
    }
    const slots = matches.length ? Math.max(...matches) : 0;
    let note = slots ? `Spectrum VRAM history: ${slots} slots (max_history capped at 64 and steps-1)` : "Spectrum history assumed in system RAM (no connected literal vram setting)";
    if (unresolved) note += "; unresolved/dynamic settings treated as system RAM";
    return { slots, note };
}

const MIB = 1024 * 1024;
const FIT = "FIT", NO_FIT = "NO_FIT", INCOMPLETE = "INCOMPLETE", OUTSIDE_CALIBRATION = "OUTSIDE_CALIBRATION", PROVISIONAL_EXTRAPOLATED = "PROVISIONAL_EXTRAPOLATED";
const HARD_LIMIT = "HARD_LIMIT";   // a limit that exists in the model / the tokenizer (cal.hard_limits)
const TEXT_VISION_KEY = "text_vision_encode", TEXT_VISION_A_ON_KEY = "text_vision_encode_a_on";
const PROVISIONAL_CLAMPED = "PROVISIONAL_CLAMPED", MODEL_INSIDE = "INSIDE", MODEL_OUTSIDE = "OUTSIDE_MODEL_TRAINED_RANGE";  // Frame coverage is reported separately from the VRAM decision.
const PROVISIONAL_UNMEASURED = "PROVISIONAL_UNMEASURED", PHASE_PROVISIONAL_UNMEASURED = "provisional_unmeasured";
const UNCALIBRATED = "uncalibrated", PROVISIONAL = "provisional", CALIBRATED = "calibrated";
const OUTSIDE_PHASE_CALIBRATION = "OUTSIDE_PHASE_CALIBRATION";
const ROUTE_ALL_KITCHEN = "all_kitchen";
const PROFILE_CUSTOM = "custom";
// Normal sampling uses 20 steps by default. The planner passes the selected step count to the sampler.
export const SAMPLING_NORMAL = "normal_custom";
const STAGE_PLANNER = "planner_node", STAGE_STEP1 = "step1";
// the order of the decodes in the graph: same classes, same reasons as audio_order_of of vram_plan.py
const AUDIO_DENOISE_RELEASE = "H3StrictDenoisePhaseRelease", AUDIO_VAE_DECODE = "VAEDecodeAudio", AUDIO_VAE_RELEASE = "H3StrictAudioVAEPhaseRelease", VIDEO_STREAM_SAVE = "H3StreamDecodeSave";
const AUDIO_ORDER_CALIBRATED = (middle) => `denoise release -> VAEDecodeAudio${middle} -> H3StreamDecodeSave`;
const AUDIO_ORDER_NOT_GIVEN = "the order of the decodes was not given (no graph)";

function pyIntDiv(a, b) { return Math.floor(a / b); }       // a, b >= 0 here, like Python's //

function selfTestNeedMib(cal, rows) {
    const s = cal.final_layer_self_test;
    const k = s.head_width, n = s.head_out;
    rows = Math.trunc(rows);
    const testBytes = rows * k * 4 + n * k * 4 + 3 * rows * n * 4;
    return testBytes / MIB + rows * n * 4 / MIB + s.extra_mib;
}

// Python's round(): halves go to the even neighbour
function pyRound(x) {
    const f = Math.floor(x), d = x - f;
    if (d < 0.5) return f;
    if (d > 0.5) return f + 1;
    return f % 2 === 0 ? f : f + 1;
}

// Compute dimensions in multiples of 32 using MiniMaxH3ResolutionPlanner's _nearest_h3_dimensions algorithm.
// The Python planner and this implementation share the constants in the calibration file's "resolution" section.
// The widget's scale on its own grid as the decimal value the widget sends: n = round((s - 0.5) / 0.05) half to even like Python, s = (50 + 5 n) / 100 (1.7, not
// 1.7000000000000002; 42 of the 1,278 sizes differ between the two). Keep rounding aligned with normalize_scale in vram_plan.py.
export function normalizeScale(cal, resolutionScale) {
    const sc = cal.resolution.scale;
    const centsMin = Math.round(sc.min * 100), centsStep = Math.round(sc.step * 100);
    return (centsMin + pyRound((Number(resolutionScale) - sc.min) / sc.step) * centsStep) / 100;
}

export function nearestDimensions(cal, aspectRatio, resolutionScale, portraitMode) {
    const r = cal.resolution;
    if (!Object.prototype.hasOwnProperty.call(r.aspect_ratios, aspectRatio)) throw new Error(`unknown aspect_ratio ${aspectRatio}`);
    const multiple = r.multiple, tolerance = r.aspect_tolerance;
    const [ratioX, ratioY] = r.aspect_ratios[aspectRatio];
    const longToShort = Math.max(ratioX, ratioY) / Math.min(ratioX, ratioY);
    const targetShort = r.base_short_edge * normalizeScale(cal, resolutionScale);
    const targetLong = targetShort * longToShort;
    let targetWidth, targetHeight;
    if (portraitMode && longToShort !== 1.0) { targetWidth = targetShort; targetHeight = targetLong; } else { targetWidth = targetLong; targetHeight = targetShort; }
    const nearby = (value) => {
        const center = Math.max(1, pyRound(value / multiple));
        const out = [];
        for (let block = Math.max(1, center - 3); block < center + 4; block++) out.push(block * multiple);
        return out;
    };
    const less = (a, b) => { for (let i = 0; i < a.length; i++) { if (a[i] < b[i]) return true; if (a[i] > b[i]) return false; } return false; };
    let best = null;
    for (const width of nearby(targetWidth)) {
        for (const height of nearby(targetHeight)) {
            const actual = Math.max(width, height) / Math.min(width, height);
            const aspectError = Math.abs(actual - longToShort) / longToShort;
            const scaleError = (Math.abs(width - targetWidth) / targetWidth + Math.abs(height - targetHeight) / targetHeight) / 2.0;
            const within = aspectError <= tolerance;
            const candidate = [within ? 0 : 1, within ? scaleError : aspectError, within ? aspectError : scaleError, width * height, width, height];
            if (best === null || less(candidate, best)) best = candidate;
        }
    }
    return [best[4], best[5]];
}

// frames must be 17k + 5 (ComfyUI would round anything else up without saying so): an input error of the planner
export function checkFrames(cal, frames) {
    const f = cal.resolution.frames;
    frames = checkInt("frames", Math.trunc(frames), f.min, f.max);
    if ((frames - 5) % 17) throw new Error(`frames は 17k+5 でなければなりません(frames must be 17k+5), got ${frames}`);
    return frames;
}

function imageTokens(cal, width, height, images) {
    const d = cal.layout.spatial_divisor;
    return images * (pyIntDiv(Math.trunc(height), d) * pyIntDiv(Math.trunc(width), d) + cal.text_rows.image_extra_tok);
}

function estimatedTextTokens(cal, promptChars) {
    return Math.ceil(Math.trunc(promptChars) / cal.text_rows.chars_per_token_upper);
}

function selfTestPeakMib(cal, rows, videoRows) {
    const m = cal.phase_models.final_layer_self_test;
    const counted = [];
    let biggest = 0, fixed = 0;
    for (const size of [Math.trunc(videoRows)].concat(m.test_rows_after_request.map((s) => Math.trunc(s)))) {
        if (size > biggest) { counted.push(size); fixed += selfTestNeedMib(cal, size); biggest = size; }
    }
    const start = m.start_upper.intercept_mib + m.start_upper.rows_coef * rows;
    return [start + fixed, fixed, start, counted];
}

// the tokens by kind; layout_rows_for_coverage (the structural rows: rows less all the conditioning tokens); see finish_layout of vram_plan.py
function finishLayout(cal, lay, textTokensSource) {
    const total = lay.text_tok + lay.image_tok;
    Object.assign(lay, { text_tokens: lay.text_tok, image_tokens: lay.image_tok, total_conditioning_tokens: total, image_count: lay.keyframes,
        text_tokens_source: textTokensSource, layout_rows_for_coverage: lay.rows_estimate - total });
    return lay;
}

function tokensRecord(lay) {
    return { text_tokens: lay.text_tokens, image_tokens: lay.image_tokens, total_conditioning_tokens: lay.total_conditioning_tokens, image_count: lay.image_count,
        text_tokens_exact: Boolean(lay.text_tok_exact), text_tokens_source: lay.text_tokens_source };
}

function layoutRows(cal, width, height, frames, firstFrame, lastFrame, promptChars, textTokens, textTokensSource) {
    const layout = cal.layout, text = cal.text_rows;
    let frameCount = Math.max(5, Math.trunc(frames));
    while (frameCount % layout.latent_frame_period !== layout.latent_frame_offset) frameCount += 1;
    const latentT = frameCount <= layout.latent_frame_offset
        ? layout.latent_t_base
        : pyIntDiv(frameCount - layout.latent_frame_offset, layout.latent_frame_period) * layout.latent_t_per_period + layout.latent_t_base;
    const latentH = pyIntDiv(Math.trunc(height), layout.spatial_divisor), latentW = pyIntDiv(Math.trunc(width), layout.spatial_divisor);
    const frameRows = latentH * latentW;
    const audioT = Math.floor(frameCount / layout.fps * layout.audio_latent_fps + 0.5);
    const keyframes = (firstFrame ? 1 : 0) + (lastFrame ? 1 : 0);
    const imageTok = keyframes * (frameRows + text.image_extra_tok);
    const exact = textTokens !== null && textTokens !== undefined;
    const textTok = exact ? Math.trunc(textTokens) : estimatedTextTokens(cal, promptChars);
    const textRows = textTok + imageTok;
    const videoRows = latentT * frameRows, audioRows = audioT * 2, keyframeRows = keyframes * frameRows;
    const lay = {
        frame_count: frameCount, latent_t: latentT, latent_h: latentH, latent_w: latentW, audio_t: audioT, keyframes,
        video_rows: videoRows, keyframe_rows: keyframeRows, audio_rows: audioRows, text_tok: textTok, image_tok: imageTok, text_tok_exact: exact,
        text_rows_estimate: textRows, rows_estimate: textRows + videoRows + audioRows + keyframeRows, text_rows_status: exact ? "exact" : text.status,
    };
    const source = exact ? (textTokensSource || "given") : "estimated from the characters of the prompt (ceil(chars / chars_per_token_upper), an upper bound)";
    return finishLayout(cal, lay, source);
}

function isLink(value) {
    return Array.isArray(value) && value.length === 2 && Number.isInteger(value[1]);
}

// The FinalLayer PreGate in the graph: same rules and same reasons as pregate_of of vram_plan.py. The self test then runs BEFORE the text encode (phase final_layer_self_test_pregate).
const PREGATE_CLASS = "H3FinalLayerPreGate", BACKEND_CLASS = "H3SamplingBackendApply", PREGATE_CONSUMER_CLASS = "MiniMaxH3ImageToVideo";
const VRAM_PLAN_OUTPUT_INDEX = 5, FRAMES_OUTPUT_INDEX = 2, FINAL_LAYER_DEFAULT = "pinned";
const PREGATE_PHASE = "final_layer_self_test_pregate", SELF_TEST_PHASE = "final_layer_self_test";

function pregateResult(active, reason) {
    return { active, reason };
}

function literalFinalLayer(node) {
    const inputs = node.inputs ?? {};
    const value = Object.prototype.hasOwnProperty.call(inputs, "final_layer") ? inputs.final_layer : FINAL_LAYER_DEFAULT;
    if (isLink(value)) return [null, "final_layer is a link"];
    return [value, null];
}

function pyRepr(value) {
    return typeof value === "string" ? `'${value}'` : String(value);
}

export function pregateOf(graph, plannerId) {
    if (graph === null || typeof graph !== "object" || Array.isArray(graph)) return pregateResult(false, "the graph cannot be read");
    if (plannerId === null || plannerId === undefined) return pregateResult(false, "the id of the planner node is not known");
    const planner = String(plannerId);
    const nodes = {};
    for (const [k, v] of Object.entries(graph)) if (v !== null && typeof v === "object" && !Array.isArray(v)) nodes[String(k)] = v;
    const fromPlanner = (node, name, index) => {
        const link = (node.inputs ?? {})[name];
        return isLink(link) && String(link[0]) === planner && link[1] === index;
    };
    const ids = (cls, name, index) => Object.keys(nodes).filter((k) => nodes[k].class_type === cls && fromPlanner(nodes[k], name, index));
    const gates = ids(PREGATE_CLASS, "vram_plan", VRAM_PLAN_OUTPUT_INDEX);
    if (gates.length !== 1) return pregateResult(false, `the graph has ${gates.length} ${PREGATE_CLASS} nodes taking the vram_plan of this planner (one is expected)`);
    let [mode, why] = literalFinalLayer(nodes[gates[0]]);
    if (mode !== "pinned") return pregateResult(false, `the final_layer of the ${PREGATE_CLASS} is ${why ?? pyRepr(mode)}, not pinned`);
    const encoders = ids(PREGATE_CONSUMER_CLASS, "length", FRAMES_OUTPUT_INDEX);
    if (!encoders.length) return pregateResult(false, `no ${PREGATE_CONSUMER_CLASS} takes its length from this planner`);
    for (const encoder of encoders) {
        const clip = (nodes[encoder].inputs ?? {}).clip;
        if (!(isLink(clip) && String(clip[0]) === gates[0])) {
            return pregateResult(false, `the clip of ${PREGATE_CONSUMER_CLASS} (node ${encoder}) does not come from the ${PREGATE_CLASS} (node ${gates[0]}): the gate would not be complete before the text encode`);
        }
    }
    const backendNodes = ids(BACKEND_CLASS, "execution_plan", VRAM_PLAN_OUTPUT_INDEX);
    if (!backendNodes.length) return pregateResult(false, `no ${BACKEND_CLASS} takes the execution_plan of this planner`);
    for (const backendNode of backendNodes) {
        [mode, why] = literalFinalLayer(nodes[backendNode]);
        if (mode !== "pinned") return pregateResult(false, `the final_layer of the ${BACKEND_CLASS} (node ${backendNode}) is ${why ?? pyRepr(mode)}, not pinned`);
    }
    return pregateResult(true, null);
}

// Whether the text encode goes through H3TextVisionBoundary with mode a1_a2_a3 (the A line); same rules and reasons as text_vision_boundary_of of vram_plan.py
const TEXT_VISION_BOUNDARY_CLASS = "H3TextVisionBoundary", TEXT_VISION_BOUNDARY_ON = "a1_a2_a3", TEXT_VISION_BOUNDARY_DEFAULT_MODE = "a1_a2_a3", TEXT_VISION_CLIP_HOPS = 32;

function boundaryResult(active, reason) {
    return { active, reason };
}

export function textVisionBoundaryOf(graph, checkFrames = false) {
    let frameW2 = checkFrames;
    if (graph === null || typeof graph !== "object" || Array.isArray(graph)) return boundaryResult(false, "the graph cannot be read");
    const nodes = {};
    for (const [k, v] of Object.entries(graph)) if (v !== null && typeof v === "object" && !Array.isArray(v)) nodes[String(k)] = v;
    const encoders = Object.keys(nodes).filter((k) => nodes[k].class_type === PREGATE_CONSUMER_CLASS);
    if (!encoders.length) return boundaryResult(false, `no ${PREGATE_CONSUMER_CLASS} in the graph`);
    for (const encoder of encoders) {
        let nodeId = encoder, found = null;
        for (let hop = 0; hop < TEXT_VISION_CLIP_HOPS; hop++) {
            const link = (nodes[nodeId].inputs ?? {}).clip;
            if (!isLink(link) || !(String(link[0]) in nodes)) break;
            nodeId = String(link[0]);
            if (nodes[nodeId].class_type === TEXT_VISION_BOUNDARY_CLASS) { found = nodeId; break; }
        }
        if (found === null) return boundaryResult(false, `the clip of ${PREGATE_CONSUMER_CLASS} (node ${encoder}) does not come from an ${TEXT_VISION_BOUNDARY_CLASS}`);
        const inputs = nodes[found].inputs ?? {};
        const mode = Object.prototype.hasOwnProperty.call(inputs, "mode") ? inputs.mode : TEXT_VISION_BOUNDARY_DEFAULT_MODE;
        if (isLink(mode)) return boundaryResult(false, `the mode of the ${TEXT_VISION_BOUNDARY_CLASS} (node ${found}) is a link`);
        if (mode !== TEXT_VISION_BOUNDARY_ON) return boundaryResult(false, `the mode of the ${TEXT_VISION_BOUNDARY_CLASS} (node ${found}) is ${pyRepr(mode)}, not ${TEXT_VISION_BOUNDARY_ON}`);
        if (frameW2) {
            let link = inputs.clip;
            const limit = isLink(link) && link[1] === 0 ? nodes[String(link[0])] : null;
            link = limit?.inputs?.clip;
            const windowNode = isLink(link) && link[1] === 0 ? nodes[String(link[0])] : null;
            frameW2 = limit?.class_type === "H3QwenVBARWatermarkLimit"
                && windowNode?.class_type === "H3QwenVBARRangeW2"
                && windowNode.inputs?.enabled === true && windowNode.inputs.backend === "stock_guarded_sweep";
        }
    }
    const result = boundaryResult(true, null);
    if (frameW2) result.frame_w2 = true;
    return result;
}

export function textVisionBoundaryNotGiven() {
    return boundaryResult(false, "the graph was not given");
}

function normalizeTextVisionBoundary(value) {
    if (value === undefined || value === null) return textVisionBoundaryNotGiven();
    if (typeof value !== "object" || Array.isArray(value) || typeof value.active !== "boolean") throw new Error(`text_vision_boundary must be {active: bool, reason} as text_vision_boundary_of gives it, got ${JSON.stringify(value)}`);
    const reason = value.reason ?? null;
    if (reason !== null && typeof reason !== "string") throw new Error(`text_vision_boundary reason must be a string or None, got ${JSON.stringify(value)}`);
    if (!value.active && !reason) throw new Error("text_vision_boundary that is not active needs a reason");
    const result = { active: value.active, reason };
    if (value.frame_w2 === true && value.active) result.frame_w2 = true;
    return result;
}

function normalizeHardLimitReasons(value) {
    if (value === undefined || value === null) return [];
    if (!Array.isArray(value) || !value.every((v) => typeof v === "string" && v)) throw new Error(`hard_limit_reasons must be a list of non-empty strings, got ${JSON.stringify(value)}`);
    return value.slice();
}

// the limits that exist (cal.hard_limits), as texts; see hard_limit_reasons_of of vram_plan.py
function hardLimitReasonsOf(cal, lay, given) {
    const h = cal.hard_limits;
    const out = (given ?? []).slice();
    if (lay.total_conditioning_tokens > h.max_conditioning_tokens) {
        out.push(`total_conditioning_tokens ${lay.total_conditioning_tokens} (text ${lay.text_tokens} + image ${lay.image_tokens}, ${lay.image_count} images) exceeds the ${h.max_conditioning_tokens} the model declares (${h.max_conditioning_tokens_source})`);
    }
    if (lay.text_tokens > h.max_text_tokens) out.push(`text_tokens ${lay.text_tokens} exceeds the ${h.max_text_tokens} the tokenizer takes (${h.max_text_tokens_source})`);
    return out;
}

function audioOrderResult(calibrated, reason, order) {
    return { calibrated, reason, order };
}

function classOf(nodes, id) {
    const node = nodes[String(id)];
    return node && typeof node === "object" && !Array.isArray(node) ? (node.class_type ?? null) : null;
}

// Whether the graph (API format: {node id: {class_type, inputs}}) runs the decodes in the order the audio phase was calibrated in; see audio_order_of of vram_plan.py (same four conditions, same reasons).
// --- the video decode the run really uses (the same rules and reasons as video_decode_of of vram_plan.py)
export const VIDEO_DECODE_KINDS = ["stream", "other", "none", "unknown"];
export const KNOWN_OUTPUT_CLASSES = ["H3StreamDecodeSave", "SaveVideo", "SaveImage", "PreviewImage", "PreviewAny", "SaveAnimatedWEBP", "SaveAnimatedPNG", "SaveAudio", "PreviewAudio", "VHS_VideoCombine"];
function isVideoDecode(classType) {
    const c = String(classType ?? "");
    return c === VIDEO_STREAM_SAVE || (c.includes("Decode") && !c.includes("Audio"));
}
export function videoDecodeOf(graph, isOutput) {
    if (graph === null || graph === undefined || typeof graph !== "object" || Array.isArray(graph)) return { kind: "unknown", stream_count: 0, other: [], reason: "the graph cannot be read" };
    const nodes = {};
    for (const [k, v] of Object.entries(graph)) if (v && typeof v === "object") nodes[String(k)] = v;
    const out = isOutput || ((c) => KNOWN_OUTPUT_CLASSES.includes(c));
    const pending = Object.keys(nodes).filter((k) => out(nodes[k].class_type));
    const run = new Set();
    while (pending.length) {
        const k = pending.pop();
        if (run.has(k) || !(k in nodes)) continue;
        run.add(k);
        for (const value of Object.values(nodes[k].inputs ?? {})) if (isLink(value)) pending.push(String(value[0]));
    }
    const decodes = [...run].filter((k) => isVideoDecode(nodes[k].class_type)).sort();
    const stream = decodes.filter((k) => nodes[k].class_type === VIDEO_STREAM_SAVE);
    const other = [...new Set(decodes.filter((k) => !stream.includes(k)).map((k) => String(nodes[k].class_type)))].sort();
    const unused = Object.keys(nodes).filter((k) => nodes[k].class_type === VIDEO_STREAM_SAVE && !run.has(k)).sort();
    const note = unused.length ? `; ${VIDEO_STREAM_SAVE} node(s) ${unused.join(", ")} are in the graph but no output uses them` : "";
    if (other.length) return { kind: "other", stream_count: stream.length, other,
        reason: `the run decodes the video with ${other.join(", ")}${stream.length ? ` (and ${VIDEO_STREAM_SAVE})` : ""}: there is no formula for it${note}` };
    if (stream.length) return { kind: "stream", stream_count: stream.length, other: [], reason: `${VIDEO_STREAM_SAVE} decodes the video (${stream.length} node${stream.length === 1 ? "" : "s"})${note}` };
    return { kind: "none", stream_count: 0, other: [], reason: `no video decode the planner recognises runs in this graph${note}` };
}
function normalizeVideoDecode(inputs) {
    const vd = inputs.video_decode;
    if (vd === undefined || vd === null) {
        const stream = inputs.video_decode_is_stream === undefined ? true : Boolean(inputs.video_decode_is_stream);
        return { kind: stream ? "stream" : "other", stream_count: stream ? 1 : 0, other: stream ? [] : ["not H3StreamDecodeSave"], reason: `given as video_decode_is_stream=${stream ? "True" : "False"}` };
    }
    if (typeof vd !== "object" || !VIDEO_DECODE_KINDS.includes(vd.kind)) throw new Error(`video_decode must be {kind: ${VIDEO_DECODE_KINDS.join(" | ")}, ...} as video_decode_of gives it, got ${pyRepr(vd)}`);
    return { kind: vd.kind, stream_count: Math.trunc(vd.stream_count ?? 0), other: (vd.other ?? []).map(String), reason: String(vd.reason ?? "") };
}

export function audioOrderOf(graph) {
    if (graph === null || typeof graph !== "object" || Array.isArray(graph)) return audioOrderResult(false, "the graph cannot be read", null);
    const nodes = {};
    for (const [k, v] of Object.entries(graph)) if (v !== null && typeof v === "object" && !Array.isArray(v)) nodes[String(k)] = v;
    const audioIds = Object.keys(nodes).filter((k) => nodes[k].class_type === AUDIO_VAE_DECODE);
    const streamIds = Object.keys(nodes).filter((k) => nodes[k].class_type === VIDEO_STREAM_SAVE);
    if (streamIds.length === 0) return audioOrderResult(false, `${VIDEO_STREAM_SAVE} is not in the graph`, null);
    if (streamIds.length !== 1) return audioOrderResult(false, `the graph has ${streamIds.length} ${VIDEO_STREAM_SAVE} nodes (one is expected)`, null);
    if (audioIds.length !== 1) return audioOrderResult(false, `the graph has ${audioIds.length} ${AUDIO_VAE_DECODE} nodes (one is expected)`, null);
    const audioId = audioIds[0], streamId = streamIds[0];
    const streamInputs = nodes[streamId].inputs || {};
    const audioLink = streamInputs.audio;
    if (!isLink(audioLink)) return audioOrderResult(false, `the audio input of ${VIDEO_STREAM_SAVE} is not a link`, null);
    const origin = String(audioLink[0]);
    let releaseId = null;
    if (origin !== audioId) {
        if (classOf(nodes, origin) !== AUDIO_VAE_RELEASE) {
            return audioOrderResult(false, `the audio input of ${VIDEO_STREAM_SAVE} comes from node ${origin} (${pyNone(classOf(nodes, origin))}), not from ${AUDIO_VAE_DECODE} or ${AUDIO_VAE_RELEASE}`, null);
        }
        const inner = (nodes[origin].inputs || {}).audio;
        if (!isLink(inner)) return audioOrderResult(false, `the audio input of ${AUDIO_VAE_RELEASE} is not a link`, null);
        if (String(inner[0]) !== audioId) {
            return audioOrderResult(false, `the audio input of ${AUDIO_VAE_RELEASE} comes from node ${inner[0]} (${pyNone(classOf(nodes, inner[0]))}), not from ${AUDIO_VAE_DECODE}`, null);
        }
        releaseId = origin;
    }
    const samples = (nodes[audioId].inputs || {}).samples;
    if (!isLink(samples)) return audioOrderResult(false, `the samples input of ${AUDIO_VAE_DECODE} is not a link`, null);
    const denoiseId = String(samples[0]);
    if (classOf(nodes, denoiseId) !== AUDIO_DENOISE_RELEASE) {
        return audioOrderResult(false, `the samples input of ${AUDIO_VAE_DECODE} comes from node ${denoiseId} (${pyNone(classOf(nodes, denoiseId))}), not from ${AUDIO_DENOISE_RELEASE}`, null);
    }
    const videoSamples = streamInputs.samples;
    if (!isLink(videoSamples)) return audioOrderResult(false, `the samples input of ${VIDEO_STREAM_SAVE} is not a link`, null);
    const wanted = releaseId !== null ? releaseId : denoiseId;
    if (String(videoSamples[0]) !== wanted) {
        return audioOrderResult(false, `the samples input of ${VIDEO_STREAM_SAVE} comes from node ${videoSamples[0]} (${pyNone(classOf(nodes, videoSamples[0]))}), not from node ${wanted} (${pyNone(classOf(nodes, wanted))})`, null);
    }
    return audioOrderResult(true, null, AUDIO_ORDER_CALIBRATED(releaseId !== null ? ` -> ${AUDIO_VAE_RELEASE}` : ""));
}

function pyNone(value) {
    return value === null || value === undefined ? "None" : value;       // Python prints None for a node that is not in the graph
}

export function audioOrderNotGiven() {
    return audioOrderResult(false, AUDIO_ORDER_NOT_GIVEN, null);
}

function normalizeAudioOrder(value) {
    if (value === undefined || value === null) return audioOrderNotGiven();
    if (typeof value !== "object" || Array.isArray(value) || typeof value.calibrated !== "boolean") throw new Error(`audio_order must be {calibrated: bool, reason, order} as audio_order_of gives it, got ${JSON.stringify(value)}`);
    const reason = value.reason ?? null, order = value.order ?? null;
    if ((reason !== null && typeof reason !== "string") || (order !== null && typeof order !== "string")) throw new Error(`audio_order reason and order must be strings or None, got ${JSON.stringify(value)}`);
    if (!value.calibrated && !reason) throw new Error("audio_order that is not calibrated needs a reason");
    return { calibrated: value.calibrated, reason, order };
}

// Read the editor as an executable graph, without calling graphToPrompt(),
// serialize(), widget.serializeValue(), or a virtual node's applyToGraph().
// Native subgraph wrappers are UI containers.  Their links resolve to actual
// nodes, and a promoted widget belongs to the containing instance, not to the
// shared definition.  Keep the complete instance path in every execution ID.
const EDITOR_DISPLAY_WIDGETS = new Set(["vram_plan_status", "audioUI", "upload", "report_text", "h3_plan_controls", "h3_output_controls"]);

export function apiGraphFromEditor(nodes, links, options = {}) {
    const records = new Map();
    const scopes = new Map();
    const graph = {};
    const asLink = (link) => Array.isArray(link) ? {
        id: link[0], origin_id: link[1], origin_slot: link[2], target_id: link[3], target_slot: link[4], type: link[5],
    } : link;
    const scopeFor = (source, scopeNodes, scopeLinks, parent = null) => {
        const path = parent ? [...parent.scope.path, parent.node.id] : [];
        const list = scopeNodes ?? source?._nodes ?? source?.nodes ?? [];
        const rawLinks = scopeLinks ?? source?.links ?? {};
        const indexedLinks = Array.isArray(rawLinks) ? new Map(rawLinks.map((x) => { const link = asLink(x); return [String(link.id), link]; })) : rawLinks;
        const scope = { source, nodes: list, links: indexedLinks, path, parent };
        for (const node of list) {
            const id = [...path, node.id].join(":");
            if (records.has(id)) throw new Error(`duplicate execution node ID: ${id}`);
            const record = { node, id, scope };
            records.set(id, record);
            if (node.subgraph && node.mode !== 2 && node.mode !== 4) {
                // Re-using a definition is legal; recursion into itself is not.
                for (let p = scope; p; p = p.parent?.scope) {
                    if (p.source === node.subgraph) throw new Error("recursive subgraph definition");
                }
                scopes.set(id, scopeFor(node.subgraph, undefined, undefined, record));
            }
        }
        return scope;
    };
    scopeFor(options.rootGraph ?? null, nodes ?? [], links ?? {});
    const getLink = (scope, id) => {
        if (id === null || id === undefined) return null;
        const direct = scope.source?.getLink?.(id);
        if (direct) return asLink(direct);
        const table = scope.links;
        return asLink(typeof table?.get === "function" ? (table.get(id) ?? table.get(String(id)) ?? table.get(Number(id))) : table?.[id]) ?? null;
    };
    const recordAt = (scope, id) => records.get([...scope.path, id].join(":"));
    const inputBoundary = (scope, link) => Boolean(scope.parent) && (link.originIsIoNode === true
        || String(link.origin_id) === String(scope.source?.inputNode?.id ?? -10));
    const mark = (record, direction, slot, visited) => {
        const key = `${record.id}[${direction}]${slot}`;
        if (visited.has(key)) throw new Error(`circular graph link at ${key}`);
        const next = new Set(visited);
        next.add(key);
        return next;
    };
    const widgetFor = (node, input) => {
        if (!input) return undefined;
        return node.getWidgetFromSlot?.(input) ?? input._widget ?? (node.widgets ?? []).find((w) =>
            (input.widgetId && w.widgetId === input.widgetId) || w.name === (input.widget?.name ?? input.name));
    };
    const boundaryValue = (parent, slot, visited, type) => {
        const input = parent.node.inputs?.[slot];
        if (!input) throw new Error(`missing subgraph input ${parent.id}[${slot}]`);
        if (input.link !== null && input.link !== undefined) return resolveInput(parent, slot, visited, type);
        const widget = widgetFor(parent.node, input);
        return widget && widget.value !== undefined ? { value: widget.value } : undefined;
    };
    const resolveInput = (record, slot, visited = new Set(), type = undefined) => {
        const next = mark(record, "I", slot, visited);
        const input = record.node.inputs?.[slot];
        if (!input || input.link === null || input.link === undefined) return undefined;
        const link = getLink(record.scope, input.link);
        if (!link) throw new Error(`missing link ${input.link} for ${record.id}.${input.name}`);
        if (inputBoundary(record.scope, link)) return boundaryValue(record.scope.parent, link.origin_slot, next, type ?? input.type);
        const origin = recordAt(record.scope, link.origin_id);
        if (!origin) throw new Error(`missing origin ${link.origin_id} for ${record.id}.${input.name}`);
        return resolveOutput(origin, link.origin_slot, type ?? input.type, next);
    };
    const typesMatch = (a, b) => {
        if (a === undefined || b === undefined || a === null || b === null) return false;
        if (["*", "", 0].includes(a) || ["*", "", 0].includes(b)) return true;
        const aa = String(a).split(",").map((x) => x.trim().toLowerCase());
        return String(b).split(",").some((x) => aa.includes(x.trim().toLowerCase()));
    };
    const resolveOutput = (record, slot, type, visited = new Set()) => {
        const next = mark(record, "O", slot, visited);
        const { node } = record;
        if (node.mode === 2) return undefined;
        if (node.mode === 4) {
            const inputs = node.inputs ?? [];
            const outputType = node.outputs?.[slot]?.type;
            let index = -1;
            if (type === "*" || type === "") index = inputs.length > slot ? slot : 0;
            else if (inputs[slot] && typesMatch(inputs[slot].type, outputType) && typesMatch(inputs[slot].type, type)) index = slot;
            else {
                index = inputs.findIndex((i) => type !== undefined && i.type === type);
                if (index < 0) index = inputs.findIndex((i) => typesMatch(i.type, outputType) && typesMatch(i.type, type));
            }
            return index < 0 ? undefined : resolveInput(record, index, next, type);
        }
        if (node.subgraph) {
            const child = scopes.get(record.id);
            if (!child) return undefined;
            const resolved = node.resolveSubgraphOutputLink?.(slot);
            let link = resolved?.link;
            if (!link) {
                const output = node.subgraph.outputNode?.slots?.[slot];
                link = output?.getLinks?.()?.[0];
                if (!link) link = getLink(child, output?.linkIds?.[0] ?? output?.links?.[0] ?? output?.link);
            }
            if (!link) return undefined;
            link = asLink(link);
            if (inputBoundary(child, link)) return boundaryValue(record, link.origin_slot, next, type);
            const origin = recordAt(child, link.origin_id);
            if (!origin) throw new Error(`missing subgraph output source ${record.id}:${link.origin_id}`);
            return resolveOutput(origin, link.origin_slot, type, next);
        }
        if (node.isVirtualNode) {
            const virtual = node.resolveVirtualOutput?.(slot);
            if (virtual) {
                const sameScope = recordAt(record.scope, virtual.node.id);
                const matches = sameScope?.node === virtual.node ? [sameScope] : [...records.values()].filter((r) => r.node === virtual.node);
                if (matches.length !== 1) throw new Error(`ambiguous virtual source for ${record.id}`);
                return resolveOutput(matches[0], virtual.slot, type, next);
            }
            // Reroutes and ordinary virtual passthroughs have no backend node.
            return resolveInput(record, slot, next, type);
        }
        return { link: [record.id, Number(slot)] };
    };
    for (const record of records.values()) {
        const { node, id } = record;
        if (node.subgraph || node.isVirtualNode || node.mode === 2 || node.mode === 4) continue;
        const classType = node.comfyClass ?? node.type;
        const inputs = {};
        for (const widget of node.widgets ?? []) {
            if (!widget.name || EDITOR_DISPLAY_WIDGETS.has(widget.name) || widget.options?.serialize === false || widget.serialize === false) continue;
            const value = widget.value;
            if (value !== null && !["string", "number", "boolean"].includes(typeof value)) continue;
            if (options.includeWidgets || ((classType === PREGATE_CLASS || classType === BACKEND_CLASS) && widget.name === "final_layer")
                || (classType === TEXT_VISION_BOUNDARY_CLASS && widget.name === "mode")) inputs[widget.name] = value;
        }
        for (const [slot, input] of (node.inputs ?? []).entries()) {
            const resolved = resolveInput(record, slot);
            if (resolved?.link) inputs[input.name] = resolved.link;
            else if (resolved && Object.prototype.hasOwnProperty.call(resolved, "value")) inputs[input.name] = resolved.value;
        }
        graph[id] = { class_type: classType, inputs };
    }
    return graph;
}

function checkInt(name, value, low, high) {
    if (!Number.isInteger(value)) throw new Error(`${name} must be an integer, got ${value}`);
    if (low !== undefined && value < low) throw new Error(`${name} must be at least ${low}, got ${value}`);
    if (high !== undefined && value > high) throw new Error(`${name} must be at most ${high}, got ${value}`);
    return value;
}

function effectiveHeadroom(cal, profile, customMib) {
    if (profile === PROFILE_CUSTOM) return [Math.trunc(customMib), false];
    const fixed = cal.profiles[profile].user_headroom_mib;
    return [fixed, Math.trunc(customMib) !== fixed];
}

// the internal profile of a planner input (the name or the label of the combo); anything else is an input error, never rounded to 4 or 8
export function modeSampling(normalSteps = 20, normalSampler = "res_multistep") {
    if (!Number.isInteger(normalSteps) || normalSteps < 1 || normalSteps > 100) throw new Error("normal_steps must be an integer from 1 to 100");
    if (typeof normalSampler !== "string" || !normalSampler) throw new Error("normal_sampler must be a non-empty sampler name");
    return [SAMPLING_NORMAL, normalSteps, normalSampler];
}

function samplingRecord(profile, lay, normalSteps = 20, normalSampler = "res_multistep") {
    return {profile, label: "Normal (variable steps)", line: "Sampling: normal H3 / variable steps", steps: normalSteps, sampler: normalSampler,
        vram_reduction_mode: false, peak_basis: null, peak_measured_max_video_rows: null, peak_unmeasured_at_this_size: false};
}

function normalizeInputs(inputs, cal) {
    const route = inputs.route ?? ROUTE_ALL_KITCHEN;
    if (route !== ROUTE_ALL_KITCHEN) throw new Error("Unknown base route");
    const backend = inputs.backend ?? "Kitchen";
    if (!["Kitchen", "Spark"].includes(backend)) throw new Error(`unknown backend ${backend}`);
    const spectrumEnabled = Boolean(inputs.spectrum_enabled ?? false);
    const spectrumHistorySlots = checkInt("spectrum_history_slots", Math.trunc(inputs.spectrum_history_slots ?? 0), 0, 64);
    const profile = inputs.vram_profile ?? "interactive";
    if (!cal.routes.includes(route)) throw new Error(`unknown route ${route}`);
    if (!Object.prototype.hasOwnProperty.call(cal.profiles, profile)) throw new Error(`unknown vram_profile ${profile}`);
    const h = cal.user_headroom;
    const custom = checkInt("user_headroom_mib", Math.trunc(inputs.user_headroom_mib ?? h.default), h.min, h.max);
    let chars = inputs.prompt_chars ?? null;
    let source = inputs.prompt_chars_source ?? null;
    if (chars === null) {
        chars = cal.text_rows.default_prompt_chars;
        source = "default (the prompt was not found)";
    } else {
        chars = checkInt("prompt_chars", Math.trunc(chars), 0);
        source = source || "given";
    }
    let tokens = inputs.text_tokens ?? null;
    if (tokens !== null) tokens = checkInt("text_tokens", Math.trunc(tokens), 0);
    // one switch and one number (the same rule as vram_plan.py): on: user_headroom_mib, off or the hidden profile 'dedicated': 0
    // null = a request without the switch: the profile rule (the same as vram_plan.py); undefined = not given: on
    const useHeadroom = inputs.use_user_headroom === undefined ? true : (inputs.use_user_headroom === null ? null : Boolean(inputs.use_user_headroom));
    const [headroom, ignored] = useHeadroom === null ? effectiveHeadroom(cal, profile, custom) : (!useHeadroom || profile === "dedicated" ? [0, true] : [custom, false]);
    const total = inputs.total_vram_mib ?? null;
    const plannerContext = inputs.planner_context ?? "with_planner";
    if (!Object.prototype.hasOwnProperty.call(cal.outside_phase_policy, plannerContext)) throw new Error(`unknown planner_context ${plannerContext}`);
    const audioOrder = normalizeAudioOrder(inputs.audio_order);
    const textVisionBoundary = normalizeTextVisionBoundary(inputs.text_vision_boundary);
    if (!inputs.first_frame && !inputs.last_frame) delete textVisionBoundary.frame_w2;
    const hardLimitReasons = normalizeHardLimitReasons(inputs.hard_limit_reasons);
    const [samplingProfile, modeSteps, modeSampler] = modeSampling(inputs.normal_steps ?? 20, inputs.normal_sampler ?? "res_multistep");
    const width = checkInt("width", Math.trunc(inputs.width), 32), height = checkInt("height", Math.trunc(inputs.height), 32);
    const divisor = cal.layout.spatial_divisor;
    if (width % divisor || height % divisor) throw new Error(`width and height must be multiples of ${divisor} (the image token count assumes it), got ${width}x${height}`);
    return {
        width, height, frames: checkInt("frames", Math.trunc(inputs.frames), 5),
        backend, spectrum_enabled: spectrumEnabled, spectrum_history_slots: spectrumHistorySlots,
        spectrum_history_note: String(inputs.spectrum_history_note ?? ""),
        ram_history_slots: spectrumEnabled ? Math.min(modeSteps,checkInt("ram_history_slots",Math.trunc(inputs.ram_history_slots ?? (spectrumHistorySlots ? 0 : 5)),0,65)) : 0,
        first_frame: Boolean(inputs.first_frame), last_frame: Boolean(inputs.last_frame),
        // The file length becomes known at queue time. Keep the full estimate until then.
        audio_guide: Boolean(inputs.audio_guide_linked || inputs.audio_guide),
        prompt_chars: chars, prompt_chars_source: String(source), text_tokens: tokens,
        text_tokens_source: String(inputs.text_tokens_source || (tokens !== null ? "given" : "estimated from the characters of the prompt")),
        aspect_ratio: inputs.aspect_ratio === undefined || inputs.aspect_ratio === null ? null : String(inputs.aspect_ratio),
        resolution_scale: inputs.resolution_scale === undefined || inputs.resolution_scale === null ? null : Number(inputs.resolution_scale),
        portrait_mode: inputs.portrait_mode === undefined || inputs.portrait_mode === null ? null : Boolean(inputs.portrait_mode),
        allow_uncalibrated: Boolean(inputs.allow_uncalibrated), allow_without_live_check: Boolean(inputs.allow_without_live_check),
        video_decode: normalizeVideoDecode(inputs), video_decode_is_stream: normalizeVideoDecode(inputs).kind === "stream", audio_order: audioOrder, final_layer_pregate: Boolean(inputs.final_layer_pregate),
        text_vision_boundary: textVisionBoundary, hard_limit_reasons: hardLimitReasons,
        sampling_profile: samplingProfile, normal_steps: samplingProfile === SAMPLING_NORMAL ? modeSteps : 20, normal_sampler: samplingProfile === SAMPLING_NORMAL ? modeSampler : "res_multistep", planner_context: plannerContext, route, vram_profile: profile,
        user_headroom_input_mib: custom, user_headroom_mib: headroom, user_headroom_input_ignored: ignored, use_user_headroom: useHeadroom,
        total_vram_mib: total === null ? null : checkInt("total_vram_mib", Math.trunc(total), 1),
        total_vram_source: String(inputs.total_vram_source || (total !== null ? "given" : "unknown")),
    };
}

function phaseStatus(cal, phase, route) {
    const override = (cal.route_phase_status ?? {})[route] ?? {};
    return override[phase] ?? cal.phase_status[phase];
}

function makePhase(status, peak, detail) {
    return Object.assign({ status, peak_mib: peak }, detail ?? {});
}

function textVisionPeakMib(cal, images, imageTok, tok, key) {
    const m = cal.phase_models[key ?? TEXT_VISION_KEY];
    return m.intercept_mib + (images > 0 ? m.image_const_mib : 0) + m.image_tok_coef * imageTok + m.tok_coef * tok + m.tok_sq_coef * tok * tok;
}

function modelKey(cal, route, phase) {
    return cal.phase_model_keys[route][phase];
}

function quadraticPeakMib(cal, key, rows) {
    const m = cal.phase_models[key];
    return m.intercept_mib + m.rows_coef * rows + m.rows2_coef * rows * rows;
}

function videoFrameTermMib(cal, mp, frames) {
    const m = cal.phase_models.video_decode_save;
    return frames === undefined || frames === null ? 0.0 : m.frame_coef * mp * Math.max(0, frames - m.frame_knee);
}

function videoPeakMib(cal, width, height, mp, frames) {
    const m = cal.phase_models.video_decode_save;
    const mpValue = mp === undefined || mp === null ? Math.trunc(width) * Math.trunc(height) / 1e6 : mp;
    return m.intercept_mib + m.mp_coef * mpValue + videoFrameTermMib(cal, mpValue, frames);
}

function audioPeakMib(cal, frames) {
    const m = cal.phase_models.audio_decode;
    return m.intercept_mib + m.frames_coef * frames;
}

function outsideRange(rng, values) {
    if (!rng) return [];
    return Object.entries(values).filter(([name, value]) => name in rng && value > rng[name][1])
        .map(([name, value]) => ({ variable: name, requested: value, measured_min: rng[name][0], measured_max: rng[name][1] }));
}

// below the measured range is never outside: the value is evaluated at the minimum (the formulas rise with their variables; not checked)
function lower(rng, name, value) {
    const low = rng && name in rng ? rng[name][0] : null;
    if (low !== null && value < low) return [low, { variable: name, requested: value, evaluated_at: low }];
    return [value, null];
}

// the range the coverage is judged against, on the structural rows; see coverage_range / _lower_rows of vram_plan.py
function coverageRange(model) {
    return model.coverage_structural_rows;
}

function lowerRows(model, structuralRows, rows) {
    const covLow = coverageRange(model).rows[0];
    const fullLow = model.measured_range.rows[0];
    const evaluated = Math.max(rows, fullLow);
    if (structuralRows < covLow) return [evaluated, { variable: "structural_rows", requested: structuralRows, measured_min: covLow, evaluated_at: evaluated }];
    return [evaluated, null];
}

function valuedPhase(cal, name, route, peak, rng, values, detail, clamped) {
    const base = phaseStatus(cal, name, route);
    if (base === UNCALIBRATED) return [makePhase(UNCALIBRATED, null, detail), []];
    const outside = outsideRange(rng, values);
    const status = (outside.length && (base === PROVISIONAL || base === CALIBRATED)) ? OUTSIDE_PHASE_CALIBRATION : base;
    const d = (clamped && clamped.length) ? Object.assign({}, detail, { clamped_below_range: clamped }) : detail;
    return [makePhase(status, Math.ceil(peak), d), outside];
}


function groupedPeak(cfg, rows, high, end) {
    const [[left, lo], [right, hi]] = cfg.grouped_rows_mib;
    const grid = cfg.pool_grid_mib, guard = Math.ceil(cfg.spread_mib / grid) * grid;
    if (rows <= right) {
        const y = lo + (hi - lo) * Math.max(0, rows - left) / (right - left) + guard;
        return Math.ceil(y / grid) * grid;
    }
    const start = Math.ceil((hi + guard) / grid) * grid;
    return start + (end - start) * (rows - right) / (high - right);
}

function candidateOf(cal, n, lay, baseline, cand) {
    const route = n.route, model = cal.model, models = cal.phase_models;
    const pregate = n.final_layer_pregate;
    const phases = {};
    for (const name of cal.phases) phases[pregate && name === SELF_TEST_PHASE ? PREGATE_PHASE : name] = makePhase(phaseStatus(cal, name, route), null);
    const extrapolated = {}, clampedPhases = {}, unmeasuredPhases = {};
    const put = (name, result, unmeasured) => {
        phases[name] = result[0];
        if (phases[name].status === OUTSIDE_PHASE_CALIBRATION) extrapolated[name] = result[1];
        else if (unmeasured && phases[name].status === PROVISIONAL && phases[name].peak_mib !== null) {
            phases[name].status = PHASE_PROVISIONAL_UNMEASURED;
            phases[name].unmeasured_reason = unmeasured;
            unmeasuredPhases[name] = unmeasured;
        }
        if (phases[name].clamped_below_range && phases[name].clamped_below_range.length) clampedPhases[name] = phases[name].clamped_below_range;
    };
    // Match the formula for the active Text/Vision path using uncapped token counts.
    const frame = frameProfile(cal, n);
    const tok = lay.text_tok + lay.image_tok;
    const tvKey = n.text_vision_boundary.active ? TEXT_VISION_A_ON_KEY : TEXT_VISION_KEY;
    let tvPeak = textVisionPeakMib(cal, lay.keyframes, lay.image_tok, tok, tvKey);
    const tvExtra = {};
    if (frame && tok <= frame.qwen_max_tokens) {
        const grid = cal.kitchen_low_rows.pool_grid_mib;
        const raw = frame.qwen_base + frame.qwen_per_1k * tok / 1000;
        const limit = Math.max(frame.qwen_floor, (Math.ceil(raw / grid) + frame.qwen_guard_pages) * grid);
        tvExtra.detail = {frame_profile:frame.version, legacy_mib:Math.ceil(tvPeak),
                          sequential_vae_calls:lay.keyframes, pool_mib:limit};
        tvPeak = Math.min(tvPeak, limit);
    }
    put("text_vision_encode", valuedPhase(cal, "text_vision_encode", route, tvPeak, null, {},
        { tok, text_tokens: lay.text_tok, image_tokens: lay.image_tok, total_conditioning_tokens: tok, image_count: lay.keyframes, text_tok_exact: lay.text_tok_exact, formula_id: tvKey, ...tvExtra }, []));
    const rows = lay.rows_estimate;
    const covRows = lay.layout_rows_for_coverage;       // the structural rows, the only rows the coverage is judged with; the formulas get `rows`
    const key2 = modelKey(cal, route, "step2_n");
    const high = models[key2].measured_range.rows[0];
    const sparkPool = n.backend === "Spark" && cal.kitchen_pool_reuse && cal.kitchen_low_rows
        && n.normal_steps === 20 && !n.audio_guide && ((!n.first_frame && !n.last_frame) || frame) ? cal.spark_low_rows : null;
    const smallSpark = sparkPool && rows >= cal.spark_estimate.min_tokens;
    const compact = (n.backend === "Kitchen" || smallSpark) && cal.kitchen_pool_reuse && rows < high ? cal.kitchen_low_rows : null;
    const pool = sparkPool || frame ? cal.kitchen_low_rows : compact;
    const grouped = n.backend === "Kitchen" && compact && pregate && n.video_decode_is_stream && (!lay.keyframes || frame)
        && n.frames <= compact.grouped_max_frames && !n.spectrum_enabled && n.normal_steps === 20
        ? groupedPeak(compact, rows, high, quadraticPeakMib(cal, key2, high)) : null;
    {
        const key = modelKey(cal, route, "step1");
        const [rowsEval, c] = lowerRows(models[key], covRows, rows);
        if (grouped !== null && c) c.evaluated_at = Math.max(rows, compact.grouped_rows_mib[0][0]);
        put("step1", valuedPhase(cal, "step1", route, grouped ?? quadraticPeakMib(cal, key, rowsEval), coverageRange(models[key]), { rows: covRows }, { detail: key, formula_id: key, rows }, c ? [c] : []));
    }
    let [rowsEval2, c3] = lowerRows(models[key2], covRows, rows);
    if (compact) {
        rowsEval2 = Math.max(rows, compact.grouped_rows_mib[0][0]);
        if (c3) c3.evaluated_at = rowsEval2;
    }
    put("step2_n", valuedPhase(cal, "step2_n", route, grouped ?? quadraticPeakMib(cal, key2, rowsEval2), coverageRange(models[key2]), { rows: covRows }, { detail: key2, formula_id: key2, rows }, c3 ? [c3] : []));
    let sparkRecord = null;
    if (n.backend === "Spark") {
        const k1 = phases.step1.peak_mib, k2 = phases.step2_n.peak_mib;
        if (route !== ROUTE_ALL_KITCHEN || k1 === null || k2 === null) throw new Error("Spark estimate requires the all-Kitchen stock route and phase estimates");
        sparkRecord = sparkEstimate(cal, rows, n.spectrum_enabled, Math.ceil(k1), Math.ceil(k2), n.spectrum_history_slots);
        if (sparkPool) {
            sparkRecord.phase_policy = {version:sparkPool.version, pregate_pool:pregate,
                stream_save:n.video_decode_is_stream, short_layout:Boolean(compact), llm_pool:false};
        }
        if (compact) {
            sparkRecord.low_rows = {version:cal.spark_low_rows.version,
                private_floor_mib:Math.ceil(quadraticPeakMib(cal, key2, high)) + sparkRecord.spectrum_mib + sparkRecord.history_mib};
        }
        if (sparkPool && sparkRecord.eligible) {
            const grid = pool.pool_grid_mib;
            const hostPages = Math.ceil(rows * sparkPool.host_first_per_1k / (1000 * grid));
            for (const [path, pages] of [["rows_gpu", sparkPool.gpu_first_min_pages],
                    ["host", Math.max(hostPages, sparkPool.host_first_min_pages)]]) {
                const tile = sparkRecord[path];
                tile.step1 += Math.min(tile.later_growth_mib, pages * grid);
            }
        }
        const ver = sparkRecord.version;
        // Keep the phase metadata/coverage registered by put(), replace only the sampling model.
        for (const phase of ["step1", "step2_n"]) {
            phases[phase] = { ...phases[phase], peak_mib: sparkRecord.stock[phase],
                detail: "Spark stock estimate", formula_id: `spark_estimate.${ver}.stock.${phase}` };
        }
    }
    const stRange = coverageRange(models.final_layer_self_test);
    const [stRows, cSt] = lowerRows(models.final_layer_self_test, covRows, rows);
    let [stPeak, stFixed, stStart, stCounted] = selfTestPeakMib(cal, stRows, lay.video_rows);
    if (pregate && pool) {
        const grid = pool.pool_grid_mib;
        const rounded = Math.ceil(selfTestNeedMib(cal, Math.max(...stCounted)) / grid) * grid;
        stFixed = sparkPool || frame ? rounded : Math.min(stFixed, rounded);
    }
    if (pregate) {
        // the self test runs before the text encode (H3FinalLayerPreGate): it starts from the process baseline of the planner, not from the use at the start of step 1
        put(PREGATE_PHASE, valuedPhase(cal, SELF_TEST_PHASE, route, baseline + stFixed, stRange, { rows: covRows, video_rows: lay.video_rows },
            { formula_id: PREGATE_PHASE, need_mib: Math.ceil(stFixed), rows: lay.video_rows, fixed_part_mib: Math.ceil(stFixed), runtime_part_mib: Math.ceil(baseline), test_rows_counted: stCounted,
                runtime_part_note: pool ? "PreGate: process baseline plus the rounded largest self-test need with pool reuse" : "the fixed part is the sum of the need of the sizes counted; the other part is the process baseline of the planner (process_baseline.outside_torch_mib): the self test runs before the text encode (H3FinalLayerPreGate)" },
            cSt ? [cSt] : []));
    } else {
        put(SELF_TEST_PHASE, valuedPhase(cal, SELF_TEST_PHASE, route, stPeak, stRange, { rows: covRows, video_rows: lay.video_rows },
            { formula_id: "final_layer_self_test", need_mib: Math.ceil(stFixed), rows: lay.video_rows, fixed_part_mib: Math.ceil(stFixed), runtime_part_mib: Math.ceil(stStart), test_rows_counted: stCounted,
                runtime_part_note: "the fixed part is the sum of the need of the sizes counted; the other part is the upper line of the process use at the start of step 1 (the self test starts from it)" },
            cSt ? [cSt] : []));
    }
    const videoRange = models.video_decode_save.measured_range;
    const [mpEval, c4] = lower(videoRange, "MP", n.width * n.height / 1e6);
    let videoNeed = videoPeakMib(cal, n.width, n.height, mpEval, n.frames);
    if (pool && n.video_decode_is_stream) {
        const grid = pool.pool_grid_mib;
        videoNeed = Math.ceil(videoNeed / grid) * grid;
        if (sparkPool) {
            videoNeed = Math.max(videoNeed + grid * sparkPool.save_guard_pages, sparkPool.save_floor_mib);
            const extra = n.spectrum_enabled ? grid * sparkPool.spectrum_save_pages : 0;
            sparkRecord.phase_policy.spectrum_tail_mib = extra;
            videoNeed += extra;
        }
    }
    let video = valuedPhase(cal, "video_decode_save", route, videoNeed, videoRange,
        { MP: n.width * n.height / 1e6, frames: n.frames }, { stream_decode: n.video_decode_is_stream, formula_id: "video_decode_save", frame_term_mib: Math.ceil(videoFrameTermMib(cal, mpEval, n.frames)) }, c4 ? [c4] : []);
    if (n.video_decode.kind !== "stream") {      // no formula for this decode (the same as vram_plan.py)
        video = [makePhase(UNCALIBRATED, null, { formula_id: "video_decode_save", no_formula: true, decode: n.video_decode.kind, decode_other: [...n.video_decode.other],
            no_formula_reason: n.video_decode.reason, reference_stream_mib: video[0].peak_mib }), []];
    }
    put("video_decode_save", video);
    const [framesEval, c5] = lower(models.audio_decode.measured_range, "frames", n.frames);
    const audioLine = audioPeakMib(cal, framesEval);
    const order = n.audio_order;
    const videoPeak = phases.video_decode_save.peak_mib;
    let audio;
    if (order.calibrated) {
        const audioValue = videoPeak === null ? audioLine : Math.max(videoPeak, audioLine);
        audio = valuedPhase(cal, "audio_decode", route, audioValue, models.audio_decode.measured_range, { frames: n.frames },
            { frames: n.frames, audio_rule: "calibrated_order_max_video", audio_order: order.order, audio_line_mib: Math.ceil(audioLine), formula_id: "audio_decode" }, c5 ? [c5] : []);
    } else {
        audio = valuedPhase(cal, "audio_decode", route, audioLine, models.audio_decode.measured_range, { frames: n.frames },
            { frames: n.frames, audio_rule: "audio_line_reference_only", audio_order: null, audio_line_mib: Math.ceil(audioLine), formula_id: "audio_decode" }, c5 ? [c5] : []);
        if (audio[0].peak_mib !== null) {
            audio = [Object.assign({}, audio[0], { status: OUTSIDE_PHASE_CALIBRATION }),
                audio[1].concat([{ variable: "audio_order", requested: order.reason, measured_min: AUDIO_ORDER_CALIBRATED(""), measured_max: AUDIO_ORDER_CALIBRATED("") }])];
        }
    }
    put("audio_decode", audio);
    const kitchenRecord = n.backend === "Kitchen" ? compareKitchen(cal, lay, phases, n) : null;
    if (compact && kitchenRecord) kitchenRecord.low_rows = {version: compact.version, grouped: grouped !== null, pregate_pool: pregate, llm_pool: false};
    if (sparkRecord) compareTiles(cal, sparkRecord, phases, n, lay);
    const valued = Object.entries(phases).filter(([, ph]) => ph.peak_mib !== null).map(([name, ph]) => [name, ph.peak_mib]);
    const peaks = valued.map(([, v]) => v);
    const selectable = Object.keys(unmeasuredPhases).length === 0;
    const out = {
        id: cand.id, route, groups: cand.groups ?? null, nocopy: cand.nocopy ?? null, kitchen_head_groups: cand.kitchen_head_groups ?? null,
        speed_rank: cand.speed_rank, phases, workflow_peak_mib: peaks.length ? Math.max(...peaks) : null,
        display_status: Object.keys(extrapolated).length ? PROVISIONAL_EXTRAPOLATED : (Object.keys(unmeasuredPhases).length ? PROVISIONAL_UNMEASURED : (Object.keys(clampedPhases).length ? PROVISIONAL_CLAMPED : "PROVISIONAL")),
        extrapolated_phases: extrapolated, clamped_phases: clampedPhases, unmeasured_phases: unmeasuredPhases, auto_selectable: selectable,
        unmeasured_reason: selectable ? null : Object.entries(unmeasuredPhases).map(([name, reason]) => `${name}: ${reason}`).join("; "),
        remaining_mib: null, shortfall_mib: null, blocking_phase: null, fits: null, reason: null,
    };
    if (kitchenRecord) out.kitchen_estimate = kitchenRecord;
    if (sparkRecord) {
        out.spark_estimate = sparkRecord;
    }
    const needTotal = n.user_headroom_mib + cal.estimation_margin_mib;
    const total = n.total_vram_mib;
    if (total !== null) {
        let worst = null, worstPhase = null;
        for (const [name, peak] of valued) {
            const shortfall = peak - (total - needTotal);
            if (worst === null || shortfall > worst) { worst = shortfall; worstPhase = name; }
        }
        out.remaining_mib = out.workflow_peak_mib === null ? null : total - out.workflow_peak_mib;
        out.shortfall_mib = worst === null ? null : Math.max(0, worst);
        if (worst !== null && worst > 0) {
            out.fits = false;
            out.blocking_phase = worstPhase;
            out.reason = `${worstPhase}: process peak ${Object.fromEntries(valued)[worstPhase]} MiB + margin ${cal.estimation_margin_mib} MiB + user headroom ${n.user_headroom_mib} MiB exceeds the total ${total} MiB by ${worst} MiB`;
        } else if (worst !== null) {
            out.fits = true;
        }
    }
    return out;
}

function outsideText(detail, rows, rowsOutside, cal) {
    const parts = [];
    if (rowsOutside) parts.push(`layout structural rows ${rows} > ${cal.outside_calibration.coverage_structural_rows_max} (the largest layout run, 2560x1440 362f first+last, less its conditioning tokens; the tokens of this request are not counted in this judgement)`);
    for (const [name, items] of Object.entries(detail)) {
        parts.push(`${name}: ${items.map((i) => `${i.variable} requested ${i.requested}, measured ${i.measured_min}..${i.measured_max}`).join(", ")}`);
    }
    return parts.join("; ");
}

function outsideCalibrationReason(cal, rows, rowsOutside, detail) {
    return `the prediction is outside the calibration (${outsideText(detail, rows, rowsOutside, cal)}); review the estimated VRAM and execution limits`;
}

// trained_max is the workflow benchmark in frames. It only affects the display.
export function modelRangeOf(cal, frames) {
    const trainedMax = cal.resolution.frames.trained_max;
    if (frames <= trainedMax) return { status: MODEL_INSIDE, frames, trained_max_frames: trainedMax };
    return { status: MODEL_OUTSIDE, frames, trained_max_frames: trainedMax };
}
export function modelRangePrefix(m) { return `workflow の検証基準(${m.trained_max_frames}f・約 15 秒)超(frames ${m.frames}):`; }
function modelRangeWarning(m) {
    return `OUTSIDE_MODEL_TRAINED_RANGE: frames ${m.frames} is above the ${m.trained_max_frames} frames this workflow uses as its basis for about 15 s (the official generation length is 15 s at most, at 24 fps); a longer video is not verified with this workflow, so the quality of the output is not known, whatever the VRAM prediction says (the status name is kept for compatibility; it is not a claim about what the model was trained on)`;      // the same words as BASIS_TEXT of vram_plan.py
}

function restricted(cal, route, restrict) { return cal.all_kitchen_candidates; }

// what formulas the plan used; see formula_record of vram_plan.py
function formulaRecord(cal, n, lay, shown, candidates) {
    const sCal = checkBaselineDetail(cal, STAGE_STEP1, lay.rows_estimate, lay.layout_rows_for_coverage);
    const video = shown.phases.video_decode_save, audio = shown.phases.audio_decode;
    const phaseFormulas = {};
    for (const [name, p] of Object.entries(shown.phases)) if (p.formula_id !== undefined && p.formula_id !== null) phaseFormulas[name] = p.formula_id;
    const cands = {};
    for (const c of candidates) cands[c.id] = { auto_selectable: c.auto_selectable, unmeasured_reason: c.unmeasured_reason };
    return {
        formula_version: cal.calibration_id, route: n.route, phase_formulas: phaseFormulas,
        s_cal_step1: { mib: Number(sCal.mib.toFixed(1)), source: sCal.source, cap_mib: sCal.cap_mib, cap_applied: sCal.cap_applied },
        audio_order: Object.assign({}, n.audio_order), audio_rule: audio.audio_rule ?? null, audio_line_mib: audio.audio_line_mib ?? null,
        text_vision: { formula: n.text_vision_boundary.active ? TEXT_VISION_A_ON_KEY : TEXT_VISION_KEY, boundary: Object.assign({}, n.text_vision_boundary) },
        video_frame_term: { frame_coef: cal.phase_models.video_decode_save.frame_coef, frame_knee: cal.phase_models.video_decode_save.frame_knee, applied_mib: video.frame_term_mib ?? null, frames: n.frames },
        candidates: cands,
    };
}

// S_cal of the check before a run; see check_baseline_detail of vram_plan.py (the same rules: the lower line capped, never extrapolated)
export function checkBaselineDetail(cal, stage, rows, structuralRows) {
    const b = cal.check_baseline;
    if (stage === STAGE_PLANNER) return { mib: Number(b.pre_node6_mib), source: "pre_node6_mib (the baseline value at conditioning start across 17 calibration runs)", cap_mib: null, cap_applied: false };
    const line = b.step1_start_lower;
    const [low, high] = line.coverage_structural_rows.rows;
    const cap = line.cap_mib ?? null;
    if (low <= structuralRows && structuralRows <= high) {
        const value = line.intercept_mib + line.rows_coef * rows;
        if (cap !== null && value > cap) return { mib: Number(cap), source: `the lower line capped at ${cap} MiB (structural rows ${structuralRows} is inside ${low}-${high}; the line at ${rows} rows gives ${value.toFixed(1)})`, cap_mib: cap, cap_applied: true };
        return { mib: value, source: `the lower line (structural rows ${structuralRows} is inside ${low}-${high}${cap === null ? "" : `; below the cap of ${cap} MiB`}; at ${rows} rows)`, cap_mib: cap, cap_applied: false };
    }
    return { mib: Number(line.outside_range_mib), source: `outside_range_mib (structural rows ${structuralRows} is outside ${low}-${high}: the line is not extrapolated)`, cap_mib: cap, cap_applied: false };
}

// Display-only counterpart of budget_suggestions. Do not assume memory is
// monotone across changes to the selected Spark route or head grouping.
export function budgetSuggestions(cal, inputs, plan) {
    if (plan.fit_status !== "NO_FIT" || plan.total_vram_mib == null) return null;
    const { width, height, frames, aspect_ratio, portrait_mode } = inputs;
    const { scale, frames: grid } = cal.resolution;
    function* shorter() {
        // Guide metadata can only be read at queue time. Never reuse the old layout.
        if (inputs.audio_guide) return;
        const anchor = Number(inputs.audio_guide_frame_idx ?? 0);
        for (let f = frames - grid.step; f >= grid.min; f -= grid.step) {
            if (inputs.audio_guide_linked && (anchor >= f || anchor < -f)) continue;
            yield { ...inputs, frames: f };
        }
    }
    function* smaller() {
        const seen = new Set([width + "x" + height]);
        const step = Math.round(scale.step * 100);
        const current = Math.round(100 * normalizeScale(cal, inputs.resolution_scale));
        for (let i = Math.min(current - step, Math.round(scale.max * 100)); i >= Math.round(scale.min * 100); i -= step) {
            const [w, h] = nearestDimensions(cal, aspect_ratio, i / 100, portrait_mode);
            const key = w + "x" + h;
            if (seen.has(key) || w > width || h > height) continue;
            seen.add(key);
            yield { ...inputs, width: w, height: h, resolution_scale: i / 100 };
        }
    }
    function choose(trials) {
        let closest = null;
        for (const trial of trials) {
            const p = buildPlan(cal, trial), peak = p.workflow_peak_mib;
            if (!p.selected || !Number.isFinite(peak) || !p.safety_judgement_complete ||
                ["HARD_LIMIT", "AUDIO_GUIDE_TOO_LONG", "OUTSIDE_CALIBRATION", "NO_FIT"].includes(p.fit_status)) continue;
            const left = p.budget_mib - p.estimation_margin_mib - peak;
            if (!(left >= 0)) continue;
            const item = {width: trial.width, height: trial.height, frames: trial.frames,
                resolution_scale: trial.resolution_scale, peak_mib: peak, remaining_mib: left};
            if (left >= 1024) return item;
            if (!closest) closest = item;
        }
        return closest;
    }
    return {keep_resolution: choose(shorter()), keep_duration: choose(smaller())};
}

export function buildPlan(cal, inputs, restrict) {
    const n = normalizeInputs(inputs, cal);
    const margin = cal.estimation_margin_mib;
    const baseline = cal.process_baseline.outside_torch_mib;
    const lay = layoutRows(cal, n.width, n.height, n.frames, n.first_frame, n.last_frame, n.prompt_chars, n.text_tokens, n.text_tokens_source);
    const total = n.total_vram_mib;
    const hardLimits = hardLimitReasonsOf(cal, lay, n.hard_limit_reasons);        // the only token-related stop that is not the VRAM budget
    const rowsOutside = lay.layout_rows_for_coverage > cal.outside_calibration.coverage_structural_rows_max;
    const list = restricted(cal, n.route, restrict);
    const candidates = list.map((c) => candidateOf(cal, n, lay, baseline, c));
    const phaseOutside = candidates.some((c) => Object.keys(c.extrapolated_phases).length > 0);
    const outside = rowsOutside || phaseOutside;
    const phasePolicy = cal.outside_phase_policy[n.planner_context];
    const blockedOutside = false;      // outside what was measured never blocks; the prediction decides (the same as vram_plan.py)
    const warnings = [];
    let selected = null;
    // Use the same candidate order and fallback as the Python planner.
    const groupsFixed = Boolean(restrict) && restrict.groups !== undefined && restrict.groups !== null;
    if (hardLimits.length || blockedOutside) selected = null;
    else if (total !== null) selected = candidates.find((c) => c.fits && (c.auto_selectable || groupsFixed)) ?? candidates.find((c) => c.fits) ?? null;
    else if (n.route === "all_kitchen") selected = candidates[0];
    const noFit = total !== null && !hardLimits.length && !blockedOutside && selected === null && !candidates.some((c) => c.fits === null);
    let shown;
    if (selected !== null) shown = selected;
    else if (total !== null) {
        shown = candidates[0];
        let best = null;
        const autoPool = candidates.filter((c) => c.auto_selectable);
        for (const c of (autoPool.length ? autoPool : candidates)) {
            const key = [c.shortfall_mib === null ? 1e9 : c.shortfall_mib, c.speed_rank];
            if (best === null || key[0] < best[0] || (key[0] === best[0] && key[1] < best[1])) { best = key; shown = c; }
        }
        if (shown.shortfall_mib === null) shown = candidates[0];
    } else shown = candidates[0];
    const incomplete = [];
    if (total === null) incomplete.push("the total VRAM is not known (CUDA is not initialized and NVML could not be read, or /system_stats could not be read): the plan is not evaluated against the GPU");
    const uncal = Object.entries(shown.phases).filter(([, p]) => p.status === UNCALIBRATED).map(([name]) => name);
    for (const name of uncal) if (shown.phases[name].no_formula) incomplete.push(`${name} has no prediction: ${shown.phases[name].no_formula_reason} (the H3StreamDecodeSave line, ${shown.phases[name].reference_stream_mib === null ? "no value" : `${shown.phases[name].reference_stream_mib} MiB`}, is a reference only, not this decode; the peak is the largest prediction of the computed phases, not a proven lower bound)`);
    if (uncal.length) incomplete.push(`the safety judgement of the whole run is not complete: uncalibrated phases without a prediction: ${uncal.join(", ")}`);
    const prov = Object.entries(shown.phases).filter(([, p]) => p.status === PROVISIONAL || p.status === OUTSIDE_PHASE_CALIBRATION || p.status === PHASE_PROVISIONAL_UNMEASURED).map(([name]) => name);
    const extrapolated = Object.keys(shown.phases).filter((name) => name in shown.extrapolated_phases);
    const modelRange = modelRangeOf(cal, n.frames);
    let blockReason = null;
    let status;
    if (hardLimits.length) {
        status = HARD_LIMIT;
        blockReason = `HARD_LIMIT: ${hardLimits.join("; ")}`;
    } else if (blockedOutside) {
        status = OUTSIDE_CALIBRATION;
        blockReason = outsideCalibrationReason(cal, lay.layout_rows_for_coverage, rowsOutside, phasePolicy === "block" ? shown.extrapolated_phases : {});
    } else if (noFit) {
        status = NO_FIT;
        blockReason = `no candidate of route ${n.backend === "Spark" ? "Spark (" + shown.spark_estimate.basis + ")" : "Kitchen (" + shown.kitchen_estimate.basis + ")"} fits the total VRAM of ${total} MiB (margin ${margin} MiB + user headroom ${n.user_headroom_mib} MiB): ${shown.reason ?? "no reason recorded"}`;
        if (shown.shortfall_mib) blockReason += ` (short by ${shown.shortfall_mib} MiB in phase ${shown.blocking_phase})`;
        const heldBack = candidates.filter((c) => c.fits && !c.auto_selectable);
        if (heldBack.length) {
            blockReason += `; fits but is not auto-selectable (not measured for it): ${heldBack.map((c) => `${c.id} (${c.unmeasured_reason})`).join("; ")}`;
        }
    } else if (incomplete.length) status = INCOMPLETE;
    else if (outside) status = PROVISIONAL_EXTRAPOLATED;
    else if (Object.keys(shown.unmeasured_phases).length) status = PROVISIONAL_UNMEASURED;
    else if (Object.keys(shown.clamped_phases).length) status = PROVISIONAL_CLAMPED;
    else status = FIT;
    if (blockReason !== null && modelRange.status === MODEL_OUTSIDE) blockReason = `${modelRangePrefix(modelRange)} ${blockReason}`;
    if (modelRange.status === MODEL_OUTSIDE) warnings.push(modelRangeWarning(modelRange));
    if (status === INCOMPLETE) warnings.push(...incomplete);
    if (outside && n.allow_uncalibrated) warnings.push(`OUTSIDE_CALIBRATION: ${outsideText(shown.extrapolated_phases, lay.layout_rows_for_coverage, rowsOutside, cal)}; the prediction is an extrapolation`);
    else if (extrapolated.length) warnings.push(`PROVISIONAL_EXTRAPOLATED: ${outsideText(shown.extrapolated_phases, lay.layout_rows_for_coverage, rowsOutside, cal)}`);
    if (Object.keys(shown.unmeasured_phases).length) {
        warnings.push(`PROVISIONAL_UNMEASURED: ${Object.entries(shown.unmeasured_phases).map(([name, reason]) => `${name}: ${reason}`).join("; ")} (the value of the current formula is used; ${
            selected !== null ? `the candidate ${shown.id} was taken because head_groups is fixed on the widget` : "it is not taken automatically"})`);
    }
    if (Object.keys(shown.clamped_phases).length) {
        warnings.push("PROVISIONAL_CLAMPED: below the measured range, evaluated at its minimum (the formulas rise with their variables; not checked): "
            + Object.entries(shown.clamped_phases).map(([name, items]) => `${name}: ${items.map((c) => `${c.variable} ${c.requested} -> ${c.evaluated_at}`).join(", ")}`).join("; "));
    }
    if (n.prompt_chars_source.startsWith("default") && n.text_tokens === null) warnings.push(`the prompt length is the default of ${n.prompt_chars} characters (${n.prompt_chars_source})`);
    const sampling = samplingRecord(n.sampling_profile, lay, n.normal_steps, n.normal_sampler);
    if (n.sampling_profile === SAMPLING_NORMAL) warnings.push("Normal sampling: the step count is not a multiplier in the peak-VRAM formula; this sampler/step combination has not been individually peak-calibrated");
    const peak = shown.workflow_peak_mib;
    const remaining = (peak === null || total === null) ? null : total - peak;
    const phases = {};
    for (const [name, p] of Object.entries(shown.phases)) phases[name] = { status: p.status, peak_mib: p.peak_mib };
    return {
        schema: 1, calibration_id: cal.calibration_id,
        inputs: {
            aspect_ratio: n.aspect_ratio, resolution_scale: n.resolution_scale, portrait_mode: n.portrait_mode,
            width: n.width, height: n.height, frames: n.frames, first_frame: n.first_frame, last_frame: n.last_frame, prompt_chars: n.prompt_chars, prompt_chars_source: n.prompt_chars_source,
            text_tokens: n.text_tokens, text_tokens_source: n.text_tokens_source, allow_uncalibrated: n.allow_uncalibrated,
            allow_without_live_check: n.allow_without_live_check, video_decode_is_stream: n.video_decode_is_stream, audio_order: n.audio_order, final_layer_pregate: n.final_layer_pregate, text_vision_boundary: n.text_vision_boundary, hard_limit_reasons: n.hard_limit_reasons, planner_context: n.planner_context, route: n.route, vram_profile: n.vram_profile, user_headroom_input_mib: n.user_headroom_input_mib, user_headroom_mib: n.user_headroom_mib, user_headroom_input_ignored: n.user_headroom_input_ignored,
            sampling_profile: n.sampling_profile,
            backend: n.backend, spectrum_enabled: n.spectrum_enabled, spectrum_history_slots: n.spectrum_history_slots,
            spectrum_history_note: n.spectrum_history_note,
            ram_history_slots: n.ram_history_slots,
            ...(n.sampling_profile === SAMPLING_NORMAL ? { normal_steps: n.normal_steps, normal_sampler: n.normal_sampler } : {}),
            ...(n.video_decode.kind !== "stream" ? { video_decode: Object.assign({}, n.video_decode) } : {}),      // only when not the stream decode
            ...(n.use_user_headroom === true ? {} : { use_user_headroom: n.use_user_headroom }),      // only when off (the same as vram_plan.py)
        },
        route: n.route, vram_profile: n.vram_profile, total_vram_mib: total, total_vram_source: n.total_vram_source,
        user_headroom_mib: n.user_headroom_mib, user_headroom_input_ignored: n.user_headroom_input_ignored, estimation_margin_mib: margin,
        budget_mib: total === null ? null : total - n.user_headroom_mib,
        layout: lay, tokens: tokensRecord(lay), hard_limit: { reasons: hardLimits, limits: { max_conditioning_tokens: cal.hard_limits.max_conditioning_tokens, max_text_tokens: cal.hard_limits.max_text_tokens } },
        text_vision_formula: n.text_vision_boundary.active ? TEXT_VISION_A_ON_KEY : TEXT_VISION_KEY, text_vision_boundary: Object.assign({}, n.text_vision_boundary),
        assumptions: ["final layer: pinned (the node default); its self test is for the video rows of the request", "release_cache on",
            `process outside torch at step 1: ${baseline} MiB (provisional, from the 15 runs of 2026-11-19)`,
            "the selection is made against the physical total VRAM less the user headroom; the free VRAM of the moment is not an input"].concat(
            n.final_layer_pregate ? [`the self test runs before the text encode (H3FinalLayerPreGate): phase ${PREGATE_PHASE} starts from the process baseline of the planner`] : []),
        candidates,
        selected: selected === null ? null : { id: selected.id, route: selected.route, groups: selected.groups, nocopy: selected.nocopy, kitchen_head_groups: selected.kitchen_head_groups, speed_rank: selected.speed_rank, ...(selected.spark_estimate ? {spark_path:selected.spark_estimate.active} : {kitchen_path:selected.kitchen_estimate.active}) },
        shown_candidate: shown.id, display_status: shown.display_status, extrapolated_phases: extrapolated, phases, formulas: formulaRecord(cal, n, lay, shown, candidates),
        workflow_peak_mib: peak, workflow_peak_is_lower_bound: uncal.length > 0, safety_judgement_complete: uncal.length === 0,
        outside_calibration: outside, allow_uncalibrated: n.allow_uncalibrated, allow_without_live_check: n.allow_without_live_check,
        extrapolated_detail: shown.extrapolated_phases, clamped_phases: shown.clamped_phases, unmeasured_phases: shown.unmeasured_phases, model_range: modelRange, outside_phase_policy: phasePolicy, planner_context: n.planner_context,
        process_baseline_mib: baseline, process_dedicated_at_preflight_mib: null,
        predicted_generation_growth_mib: peak === null ? null : peak - baseline,
        predicted_remaining_before_external_mib: remaining, external_estimate_mib: null,
        predicted_effective_remaining_mib: remaining, predicted_remaining_mib: remaining,
        fit_status: status, block_reason: blockReason, incomplete_reasons: incomplete, provisional_phases: prov, warnings,
        sampling_profile: n.sampling_profile, expected_steps: sampling.steps, ...(n.sampling_profile === SAMPLING_NORMAL ? { expected_sampler: sampling.sampler } : {}), sampling,
        backend: n.backend, spectrum_enabled: n.spectrum_enabled, spectrum_history_slots: n.spectrum_history_slots,
        spectrum_history_note: n.spectrum_history_note, spark_estimate: shown.spark_estimate ?? null, kitchen_estimate: shown.kitchen_estimate ?? null,
        ram_estimate: ramPhases(cal, n, lay, shown, ramEstimate(cal, lay.rows_estimate, shown, n.ram_history_slots)),
    };
}

// The live display only estimates the text tokens from the characters (an upper bound; the backend counts them with the tokenizer). the size of the estimate is no reason for a colour by itself (no
// token range exists any more): only a BLOCK that the VRAM budget (NO_FIT) or the layout rows (OUTSIDE_CALIBRATION) decide with the ESTIMATED tokens and that goes away with no text tokens at all is decided by
// the estimate and not by the layout, so the display shows it as undetermined (WARNING) instead of BLOCK. Display only: the backend's verdict (with the exact count) is the one that decides. A HARD_LIMIT is
// never undetermined (the model's context is a limit whatever the text is). Returns null when the verdict does not depend on the estimate (tokens given, not a BLOCK, or still a BLOCK at 0 tokens).
export function tokenEstimateCheck(cal, inputs, plan) {
    if ((inputs.text_tokens ?? null) !== null || plan.layout.text_tok_exact) return null;
    if (plan.fit_status !== "NO_FIT" && plan.fit_status !== "OUTSIDE_CALIBRATION") return null;
    const lower = buildPlan(cal, { ...inputs, text_tokens: 0, text_tokens_source: "the lower bound of the live display (0 tokens)" });
    if (lower.fit_status === "NO_FIT" || lower.fit_status === "OUTSIDE_CALIBRATION") return null;
    return { estimated_text_tok: plan.layout.text_tok, estimated_fit_status: plan.fit_status, lower_text_tok: 0, lower_fit_status: lower.fit_status, lower_selected: lower.selected ? lower.selected.id : null };
}
