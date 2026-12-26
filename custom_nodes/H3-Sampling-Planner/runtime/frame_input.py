# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 katari and contributors
'''the optional first / last frame of the bundled workflow. One node class, used twice (first frame, last frame).

"(なし)" or use_image off gives no IMAGE (None): the same value a bypassed or unconnected Load Image hands on (ComfyUI passes nothing, and every consumer of the workflow
tests ``is not None``: the planner and MiniMaxH3ImageToVideo), so T2V / F2V / L2V / FL2V follow from which images are in use, with no dummy
image. A file is read by ComfyUI's own Load Image (nodes.LoadImage.load_image, the IMAGE output; the MASK is not used by the workflow), so the tensor is the one Load Image
gives. The fingerprint is the sha256 of the file, as Load Image's IS_CHANGED: a file replaced under the same name runs this node, the planner and what follows again.
Importing this module touches neither upstream nor the GPU.'''

import os

from comfy_api.latest import io

NO_IMAGE = '(なし)'      # the first choice: no image (not a file; nothing is read)
NODE_ID = 'H3FrameInput'


def _input_image_files():
    '''The images of ComfyUI's input directory, as Load Image lists them (files only, content type image, sorted).'''
    import folder_paths
    input_dir = folder_paths.get_input_directory()
    try:
        names = [f for f in os.listdir(input_dir) if os.path.isfile(os.path.join(input_dir, f))]
    except OSError:
        names = []
    return sorted(folder_paths.filter_files_content_types(names, ['image']))


def image_input_in_use(image, use_image):
    '''Whether H3FrameInput hands an image on: a file is chosen and use_image is on.'''
    return bool(use_image) and image not in (None, '', NO_IMAGE)


class H3FrameInput(io.ComfyNode):
    '''The first or the last frame of the video (optional). See the module docstring.'''

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id=NODE_ID,
            display_name='H3 Frame Input（任意）',
            category='MiniMax H3/Planner',
            description=('先頭または末尾のフレームに使う画像(任意)。「(なし)」のまま、または use_image を false にすると、画像なしとして扱います(ダミー画像は作りません)。'
                         '先頭・末尾の有無で T2V / F2V / L2V / FL2V が決まります。画像は ComfyUI の Load Image と同じ処理で読みます。'),
            inputs=[
                io.Combo.Input('image', upload=io.UploadType.image, options=[NO_IMAGE] + _input_image_files(), default=NO_IMAGE),
                io.Boolean.Input('use_image', default=True),
            ],
            outputs=[io.Image.Output(display_name='IMAGE')],
        )

    @classmethod
    def execute(cls, image, use_image=True):
        if not image_input_in_use(image, use_image):
            return io.NodeOutput(None)
        import nodes
        return io.NodeOutput(nodes.LoadImage().load_image(image)[0])

    @classmethod
    def fingerprint_inputs(cls, image, use_image=True):
        if not image_input_in_use(image, use_image):
            return 'none'
        import nodes
        return nodes.LoadImage.IS_CHANGED(image)

    @classmethod
    def validate_inputs(cls, image, use_image=True):
        if not image_input_in_use(image, use_image):
            return True
        import nodes
        return nodes.LoadImage.VALIDATE_INPUTS(image)
