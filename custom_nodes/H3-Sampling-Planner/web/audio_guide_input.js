// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 katari and contributors
// H3 Audio Guide Input uses ComfyUI's audio upload widget. The frontend gives the audio player that widget needs (AUDIO_UI, the "audioUI" input) only to its own
// audio nodes (Load Audio, Save Audio, ...), so the node is given the same input here; without it the upload widget fails while the node is built.
import { app } from "../../scripts/app.js";

const NO_AUDIO = "(なし)";      // the first choice of the node (runtime/audio_guide.py NO_AUDIO)

app.registerExtension({
    name: "H3.SamplingPlanner.AudioGuideInput",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== "H3AudioGuideInput") return;
        const required = nodeData.input?.required;
        if (!required || required.audioUI) return;
        // the player must be built before the upload widget (as for Load Audio, where the frontend adds it before the "upload" entry): re-insert "upload" after it
        const upload = required.upload;
        delete required.upload;
        required.audioUI = ["AUDIO_UI", {}];
        if (upload !== undefined) required.upload = upload;
        // "(なし)" is not a file: keep the player empty instead of asking the server for it (a 404 each time)
        const created = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = created?.apply(this, arguments);
            const audio = this.widgets?.find((w) => w.name === "audio");
            const player = this.widgets?.find((w) => w.name === "audioUI");
            const clear = () => { if (audio?.value === NO_AUDIO && player?.element) { player.element.removeAttribute("src"); player.element.load?.(); } };
            if (audio) {
                const callback = audio.callback;
                audio.callback = function () { const out = callback?.apply(this, arguments); clear(); return out; };
            }
            queueMicrotask(clear);
            return r;
        };
    },
});
