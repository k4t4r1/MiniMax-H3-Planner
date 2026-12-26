# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 katari and contributors
'''shows the planner's PLAN_REPORT (a string) on the node, in place of ComfyUI's PreviewAny.

Why not PreviewAny: it calls torch.set_printoptions(edgeitems=6) and then torch.set_printoptions() with no arguments, which does not reset edgeitems
(comfy_extras/nodes_preview_any.py, ComfyUI 0.42.1), so every later repr() of a tensor in the process changes (a record, not a value: observed in float print formattings repr of a
zero latent). This node touches no global state: the string goes to the node's ui as it is. An output node, so it runs when the planner blocks too (PLAN_REPORT is the one
output the planner does not block). Importing this module touches neither upstream nor the GPU.'''

from comfy_api.latest import io

NODE_ID = 'H3PlanReportView'


class H3PlanReportView(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id=NODE_ID,
            display_name='H3 Plan Report View',
            category='MiniMax H3/Planner',
            description=('H3 Sampling Planner の PLAN_REPORT(文字列)をそのまま表示します。planner が BLOCK したときも表示します。'
                         'PreviewAny と違い、PyTorch の表示設定(printoptions)を変えません。'),
            inputs=[io.String.Input('report', force_input=True)],
            outputs=[],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, report):
        text = report if isinstance(report, str) else str(report)
        return io.NodeOutput(ui={'text': [text]})
