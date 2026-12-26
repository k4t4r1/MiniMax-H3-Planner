// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 katari and contributors
// the frontend side of H3 Frame Input (the optional first / last frame) and H3 Plan Report View (PLAN_REPORT on the node, in place of PreviewAny).
import { app } from "../../scripts/app.js";

const NO_IMAGE = "(なし)";      // the first choice of H3 Frame Input (runtime/frame_input.py NO_IMAGE)

app.registerExtension({
    name: "H3.SamplingPlanner.FrameAndReport",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name === "H3FrameInput") {
            const created = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function () {
                const r = created?.apply(this, arguments);
                const image = this.widgets?.find((w) => w.name === "image");
                if (!image || this.h3EmptyPreviewGuard) return r;
                this.h3EmptyPreviewGuard = true;
                const empty = () => image.value === NO_IMAGE || image.value === "" || image.value == null;
                const clear = () => {
                    if (!empty()) return;
                    this.imgs = undefined;
                    this.images = undefined;
                    this.imageIndex = null;
                    // In frontend 1.55, deleting through this public proxy also
                    // removes the reactive nodeOutputStore entry synchronously.
                    const graph = this.graph;
                    // Delayed callbacks may outlive removal or a workflow switch.
                    // Only the current graph's owning node may clear shared output.
                    if (graph && (graph === app.graph || graph.rootGraph === app.graph)
                        && graph.getNodeById?.(this.id) === this) {
                        const id = graph !== app.graph && graph.id ? `${graph.id}:${this.id}` : String(this.id);
                        if (app.nodeOutputs) delete app.nodeOutputs[id];
                    }
                    this.setDirtyCanvas?.(true, true);
                };
                const matchesSelection = (img) => {
                    // A real file A can finish after the user selected B. Keep
                    // B's preview instead of accepting A's late completion.
                    const source = img?.dataset?.fileUrl ?? img?.src;
                    if (!source || typeof image.value !== "string") return true;
                    try {
                        const url = new URL(source, img?.baseURI ?? globalThis.location?.href ?? "http://localhost/");
                        const filename = url.searchParams.get("filename");
                        if (filename === null) return true; // blob/custom previews retain their native behavior
                        const annotation = /\s*\[(input|output|temp)\]\s*$/i.exec(image.value);
                        const wanted = annotation ? image.value.slice(0, annotation.index) : image.value;
                        const folder = url.searchParams.get("subfolder");
                        return (folder ? `${folder}/${filename}` : filename) === wanted
                            && (url.searchParams.get("type") ?? "input") === (annotation?.[1]?.toLowerCase() ?? "input");
                    } catch (error) { return true; }
                };
                for (const name of ["isLoading", "imgs"]) {
                    const own = Object.getOwnPropertyDescriptor(this, name);
                    if (own?.configurable === false) continue;
                    let descriptor = own;
                    for (let proto = Object.getPrototypeOf(this); !descriptor && proto; proto = Object.getPrototypeOf(proto)) descriptor = Object.getOwnPropertyDescriptor(proto, name);
                    let value = descriptor?.get ? descriptor.get.call(this) : this[name];
                    const read = () => descriptor?.get ? descriptor.get.call(this) : value;
                    const write = (next) => { if (descriptor?.set) descriptor.set.call(this, next); else value = next; };
                    Object.defineProperty(this, name, {
                        configurable: true, enumerable: own?.enumerable ?? true,
                        get: () => {
                            // useNodePreview.showPreview reads isLoading before
                            // producing URLs. This also covers its initial RAF,
                            // which does not call the image widget callback.
                            if (name === "isLoading" && empty()) { clear(); return true; }
                            return name === "imgs" && empty() ? undefined : read();
                        },
                        set: (next) => {
                            if (name === "imgs") {
                                if (empty()) next = undefined;
                                else if (Array.isArray(next) && next.some((img) => !matchesSelection(img))) return;
                            }
                            write(next);
                        },
                    });
                }
                // Preserve the native callback: file selection, upload and
                // other extensions still receive it with the original args.
                const callback = image.callback;
                image.callback = function () { const out = callback?.apply(this, arguments); queueMicrotask(clear); return out; };
                queueMicrotask(clear);
                return r;
            };
        }
        if (nodeData?.name === "H3PlanReportView") {
            const created = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function () {
                const r = created?.apply(this, arguments);
                // a head above the body says whose report it is and whether it matches the inputs now (written by vram_plan_display.js, which keeps the queue fingerprints)
                const box = document.createElement("div");
                box.style.cssText = "width:100%;height:100%;display:flex;flex-direction:column;box-sizing:border-box";
                const head = document.createElement("div");
                head.style.cssText = "display:none;font:11px sans-serif;line-height:1.35;padding:2px 2px 3px;flex:0 0 auto";
                const area = document.createElement("textarea");
                area.readOnly = true;
                area.placeholder = "実行すると PLAN_REPORT が表示されます";
                area.style.cssText = "width:100%;flex:1 1 auto;min-height:0;font:11px monospace;white-space:pre;overflow:auto;resize:none;box-sizing:border-box";
                box.append(head, area);
                this.h3ReportArea = area;
                this.h3ReportHead = head;
                const widget = this.addDOMWidget?.("report_text", "h3_plan_report", box, { serialize: false, getValue: () => area.value, setValue: () => {} });
                if (widget) widget.serialize = false;      // a display only: nothing in the saved workflow, nothing in the request
                if (!this.size || this.size[1] < 240) this.setSize?.([Math.max(this.size?.[0] ?? 0, 420), 240]);
                return r;
            };
            const executed = nodeType.prototype.onExecuted;
            nodeType.prototype.onExecuted = function (message) {
                const r = executed?.apply(this, arguments);
                const text = message?.text;
                if (this.h3ReportArea && text !== undefined) this.h3ReportArea.value = Array.isArray(text) ? text.join("") : String(text);
                return r;
            };
        }
    },
});
