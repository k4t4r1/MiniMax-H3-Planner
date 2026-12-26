# SPDX-License-Identifier: GPL-3.0-or-later
"""Ref2VA preflight metadata. No model loads, directory scans or retained tensor IDs."""
from . import reference_memory as memory


def _loader_matches(kind, opts, role):
    import folder_paths
    custom, standard, field = {
        'text': ('H3RuntimeTextEncoderLoader', 'CLIPLoader', 'clip_name'),
        'video': ('H3RuntimeVideoVAELoader', 'VAELoader', 'vae_name'),
    }[role]
    if kind not in (custom, standard):
        return False
    if role == 'text' and (opts.get('type') != 'minimax' or opts.get('device', 'default') != 'default'):
        return False
    choices = getattr(memory._registered_module(custom), 'choices', None)
    name = opts.get(field)
    if choices is None or not isinstance(name, str):
        return False
    category, _, recommended = choices.ROLES[role]
    def basename(value):
        return choices.normalized(value).rsplit('/', 1)[-1]
    if kind == custom and choices._is_auto(name, role):
        # Use only a valid cached listing, and only an unambiguous recommended
        # basename. Calling resolve() here could rescan the whole inventory.
        cached = folder_paths.cached_filename_list_(category)
        names = [v for v in cached[0] if basename(v) == recommended] if cached else []
        if len(names) != 1:
            return False
        name = names[0]
    if basename(name) != recommended:
        return False
    path = folder_paths.get_full_path(category, name)
    if not path:
        return False
    if role == 'video':
        return choices._vae_header_role(choices.file_identity(path)) == 'video'
    return choices.classify(folder_paths, category, name) == role


def _eligible(graph, planner_id, facts):
    from comfy import memory_management, model_management
    from . import vram_plan as vp, text_vision_boundary as boundary

    def source(link):
        if not vp._is_link(link) or link[1] != 0:
            return None, {}
        node = graph.get(str(link[0])) or {}
        return node.get('class_type'), node.get('inputs') or {}

    def owned(link):
        return vp._is_link(link) and str(link[0]) == str(planner_id) and link[1] == vp.FRAMES_OUTPUT_INDEX
    encoders = [node['inputs'] for node in graph.values() if node.get('class_type') == 'H3ReferenceToVideo'
                and owned((node.get('inputs') or {}).get('length'))]
    if len(encoders) != 1:
        return 'encoder'
    target = encoders[0]
    boundary_active = vp.text_vision_boundary_of(graph)['active']
    seen = set()
    link = target.get('clip')
    # Only known passthroughs, one of each. Unknown wrappers, cycles and linked
    # switches cannot prove the prefill path and use the conservative estimate.
    while True:
        kind, opts = source(link)
        if kind in seen:
            return 'duplicate'
        seen.add(kind)
        if kind == 'H3QwenVBARRangeW2':
            if opts.get('enabled') is not True or opts.get('backend', 'stock_guarded_sweep') != 'stock_guarded_sweep':
                if opts.get('enabled') is False:
                    facts['w2'] = 'disabled'
                return 'w2'
        elif kind == 'H3TextVisionBoundary':
            if opts.get('mode') != vp.TEXT_VISION_BOUNDARY_ON:
                boundary_active = False
        elif kind not in ('H3FinalLayerPreGate', 'H3QwenVBARWatermarkLimit'):
            if 'H3QwenVBARRangeW2' not in seen:
                if kind in ('H3RuntimeTextEncoderLoader', 'CLIPLoader'):
                    facts['w2'] = 'absent'
                return 'w2'
            break
        link = opts.get('clip')
    if kind not in ('H3RuntimeTextEncoderLoader', 'CLIPLoader'):
        return 'text_path'
    facts['w2'] = 'enabled'
    if not boundary_active:
        return 'boundary'
    if not (model_management.is_nvidia() and memory_management.aimdo_enabled and not model_management.args.cpu_vae):
        return 'dynamic_cuda'
    if not (memory.ENABLE_W1 and memory.ENABLE_VAE_RELEASE and memory.ENABLE_EMBED_RELEASE
            and callable(getattr(boundary, 'reference_scope', None))):
        return 'disabled'
    window_module = memory._registered_module('H3QwenVBARRangeW2')
    release = memory._registered_module('H3StrictConditioningPhaseRelease')
    if (not callable(getattr(window_module, 'reference_window', None))
            or not all(callable(getattr(release, fn, None)) for fn in
                       ('_strict_vae_patcher', '_strict_release_patcher', '_strict_vbar_snapshot'))):
        return 'adaptive_api'
    if not _loader_matches(kind, opts, 'text'):
        return 'text_loader'
    if not _loader_matches(*source(target.get('vae')), 'video'):
        return 'video_vae'
    return None


def memory_policy(graph, planner_id):
    """Eligibility by graph and loaded APIs. Actual use is recorded by reference_memory."""
    facts = dict(w2='unknown')
    try:
        reason = _eligible(graph, planner_id, facts)
    except (AttributeError, ImportError, IndexError, KeyError, OSError, RuntimeError, TypeError, ValueError):
        reason = 'unknown'
    return dict(version='ref_vae_w1_embedding_v1', eligible=reason is None, reason=reason,
                trim=memory.ENABLE_VIDEO_TRIM, **facts)


def cpu_inputs(pack):
    """Logical input bytes, counted before any trim. Account for shared CPU views.

    Dense contiguous views use the exact union of byte ranges per storage.
    For non-contiguous views count each distinct view once, capped at storage size.
    No pointer, data or tensor leaves this function.
    """
    stores = {}
    logical = count = 0
    for group in ('ref_images', 'ref_videos'):
        for batch in pack[group].values():
            if getattr(getattr(batch, 'device', None), 'type', None) != 'cpu':
                continue
            size = batch.numel() * batch.element_size()
            logical += size
            count += 1
            storage = batch.untyped_storage()
            ranges, views = stores.setdefault((storage.data_ptr(), storage.nbytes()), ([], {}))
            start = batch.storage_offset() * batch.element_size()
            if batch.is_contiguous():
                ranges.append((start, start + size))
            else:
                views[(start, tuple(batch.shape), batch.stride(), batch.element_size())] = size
    total = 0
    approximate = False
    for (_, capacity), (ranges, views) in stores.items():
        covered = end = 0
        for left, right in sorted(ranges):
            covered += max(0, right - max(end, left))
            end = max(end, right)
        total += min(capacity, covered + sum(views.values()))
        approximate |= bool(views)
    return dict(logical_bytes=logical, unique_bytes=total, cpu_inputs=count,
                cpu_storages=len(stores), approximate=approximate)


def buffer_sizes(pack, reference, trim):
    """Separate logical byte counts. These buffers overlap at different times.

    Stock _resize uses a CPU fp32 list and a CPU fp32 stack even for GPU inputs.
    The preceding video's frames still exist while the next _resize is running.
    Advanced indexing copies sampled frames, and the tokenizer's odd-frame pad
    copies the whole sampled batch. The VAE output is expressed as fp32 equivalent.
    """
    images = samples = pads = previous = peak_stack = latents = 0
    streamed_bytes = largest_clip = 0
    for item in reference['items']:
        video = item['kind'] == 'video'
        batch = pack['ref_videos' if video else 'ref_images'][item['slot']]
        rgb = item['width'] * item['height'] * 3
        streamed = video and pack.get('streamed')
        allocated = item['input_frames'] if video and not trim and not streamed else item['frames']
        if streamed:
            raw = item['input_width'] * item['input_height'] * 12
            streamed_bytes += raw * item['input_frames']
            largest_clip = max(largest_clip, allocated * rgb * 4)
            peak_stack = max(peak_stack, allocated * rgb * 4 + raw + rgb * 8)
            frame = 4 * rgb
        else:
            peak_stack = max(peak_stack, previous + allocated * rgb * 4 * 2)
            frame = batch.element_size() * rgb if batch.device.type == 'cpu' else 0
        if video:
            previous = 0 if streamed else allocated * frame
            samples += item['samples'] * frame
            if item['samples'] % 2:
                pads += (item['samples'] + 1) * frame
        else:
            images += frame
        latents += item['latent_t'] * (item['width'] // 16) * (item['height'] // 16) * 24 * 4
    extra = dict(stream_input_bytes_avoided=streamed_bytes, largest_stream_clip_bytes=largest_clip) if streamed_bytes else {}
    return dict(**extra, resized_pictures_cpu_bytes=images, sampled_videos_cpu_bytes=samples,
                padded_copies_cpu_bytes=pads, last_resized_video_cpu_bytes=previous,
                max_lanczos_stack_with_previous_cpu_bytes=peak_stack,
                reference_latents_fp32_bytes=latents)
