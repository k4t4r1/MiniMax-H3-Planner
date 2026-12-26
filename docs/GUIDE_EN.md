# User Guide: Setup, Settings & Troubleshooting

[Back to English README](../README_EN.md) · [日本語ガイド](GUIDE_JA.md) · [Full Results](RESULTS.md) · [Stock vs. Kit Benchmarks](BENCHMARKS.md)

## Contents

1. [System Requirements, Layout, Reinstalling & Uninstalling](#setup)
2. [Model Weights & ComfyUI Launch Flags](#models)
3. [Working with Inputs (FL2VA, Ref2VA, Streaming Video, Audio Guide & LoRAs)](#references) — including [Streaming Large Video References](#stream)
4. [Reading the Planner UI & Parameter Reference](#planner) — status colors, UI labels, `17k + 5` frame table, and VRAM/RAM math
5. [Troubleshooting by Symptom](#troubleshooting)

---

<a id="setup"></a>
## 1. System Requirements, Layout, Reinstalling & Uninstalling

### Platform & Validated Stack

This kit targets **Windows x64 with an NVIDIA GPU**. Its pinned final layer calls Windows CUDA 13 `cuBLASLt`, and the Spark head-split library (`spark_tiles_multi.dll`) is shipped as a Windows x64 DLL. Linux, macOS, and AMD GPUs are untested and unsupported.

The memory optimizations run entirely inside custom nodes. You can leave the source code of ComfyUI and both external nodes untouched.

**How to read the VRAM figures.** The 16 GB in the table describes the development and test GPU. The planner imposes no fixed VRAM minimum or maximum. It uses the selected GPU’s total VRAM to calculate the budget. The tables report ComfyUI process peaks. The display and other applications also use VRAM, so a measured peak alone cannot tell you which GPU capacity a job needs.

| Component | Tested Configuration | Notes |
|---|---|---|
| **ComfyUI / Frontend** | [0.49.0](https://github.com/Comfy-Org/ComfyUI/releases/tag/v0.49.0) / 1.61.21 | `H3-Sampling-Planner` requires ComfyUI `>= 0.48.0` |
| **Python / PyTorch** | 3.13.14 / 2.14.1+cu130 | Do not replace a working PyTorch setup solely to match minor build numbers |
| **Python Packages** | `comfy-kitchen` 0.2.44, `comfy-aimdo` 0.6.2, `PyAV` 19.0.2 | Installed inside ComfyUI's Python environment |
| **Tested GPU** | NVIDIA RTX 4070 Ti SUPER 16 GB (SM89) | CUDA DLL targets SM80/86/89/90/100/120/121; hardware-tested on SM89 |
| **System RAM** | Across 42 kit runs, peak physical RAM usage (Working Set) was 24.9–33.4 GiB and peak private commit (Private Bytes) was 27.0–43.1 GiB. | 32 GB+ physical RAM recommended (64 GB+ and ample pagefile for 2K/long runs or host offload) |
| **External Custom Nodes** | [H3-Optimizations (tested `main` revision `cbb2ff0`)](https://github.com/Zironic/H3-Optimizations/tree/cbb2ff0b42c35b787de309932528333d1dd86f43)<br>[ComfyUI-Spectrum-MiniMax-H3](https://github.com/xmarre/ComfyUI-Spectrum-MiniMax-H3/tree/7df883bb2361b7884ad789e97effd1dc37c8963a) 0.2.30 | Both are required by all 7 example workflows (even with Spectrum OFF). Keep unmodified |

> **Not Bundled:** ComfyUI itself, Python, GPU drivers, the two external node repositories, and MiniMax H3 model weights must be installed separately.

All examples require DynamicVRAM. Run the [startup checks](#runtime-check) after installation.

<a id="h3-optimizations"></a>
### Install the tested H3-Optimizations revision

Use [H3-Optimizations (tested `main` revision `cbb2ff0`)](https://github.com/Zironic/H3-Optimizations/tree/cbb2ff0b42c35b787de309932528333d1dd86f43). The version label stayed the same across [the next change, `f195ca4`](https://github.com/Zironic/H3-Optimizations/commit/f195ca494c876007ad7fa04561c30af49ed2b0c2). With the same `Lower VRAM (slower)` option, supported native INT8 paths switched from one shared scale for V to a scale per chunk. This can change rounding and break bit-for-bit agreement with stock output. The effect depends on the execution path. The version label and UI selection alone cannot identify the calculation.

Stop ComfyUI and choose one installation method.

- **ZIP** — Move any existing H3-Optimizations folders outside `custom_nodes`. Extract [the pinned ZIP](https://github.com/Zironic/H3-Optimizations/archive/cbb2ff0b42c35b787de309932528333d1dd86f43.zip). Place the folder containing `__init__.py` directly at `ComfyUI/custom_nodes/H3-Optimizations`. “Download ZIP” on the repository homepage tracks the current branch tip.
- **Git** — In the H3-Optimizations clone, run `git switch --detach cbb2ff0b42c35b787de309932528333d1dd86f43`.

Update tools may replace this revision. To reproduce the tests, compare the original extracted folder suffix or the output of `git rev-parse HEAD` with this ID.

```text
cbb2ff0b42c35b787de309932528333d1dd86f43
```

<a id="spectrum-install"></a>
### Install Spectrum and check the version

[Download the tested ZIP](https://github.com/xmarre/ComfyUI-Spectrum-MiniMax-H3/archive/7df883bb2361b7884ad789e97effd1dc37c8963a.zip) for [Spectrum 0.2.30, commit `7df883b`](https://github.com/xmarre/ComfyUI-Spectrum-MiniMax-H3/tree/7df883bb2361b7884ad789e97effd1dc37c8963a). Extract it and place the folder containing `__init__.py` and `pyproject.toml` at `ComfyUI/custom_nodes/ComfyUI-Spectrum-MiniMax-H3/`. All seven examples include a Spectrum node even when forecasting is off.

1. Check `version` under `[project]` in `pyproject.toml`. We tested `0.2.30`. The latest download may differ.
2. If enabling Spectrum produces `Spectrum ON requires` or `unsupported`, stop ComfyUI, move duplicate copies out of `custom_nodes` and check against the unmodified tested version. Restart ComfyUI and reload the browser.
3. If only Spectrum ON fails, keep the node installed and try an OFF example. The integration checks the functions and parameters it uses. If the issue persists, [report](../CONTRIBUTING.md) the version and first error.

### Directory Layout

1. Stop ComfyUI and back up your setup. If any of the three folders already exist, move them outside the directories ComfyUI scans.
2. Install [the tested H3-Optimizations revision](#h3-optimizations) and `ComfyUI-Spectrum-MiniMax-H3`.
3. Copy **the three folders inside `custom_nodes/`** directly into `ComfyUI/custom_nodes/` and verify each folder has `__init__.py` immediately inside it:

```text
ComfyUI/
├─ custom_nodes/
│  ├─ H3-Sampling-Planner/          Planner UI, VRAM/RAM estimates, route selection & export
│  ├─ H3ModelLoaders/               Role-checked model loaders & 10-slot model LoRA stack
│  ├─ ComfyUI-H3-Adaptive-VRAM/     Qwen VBAR window & strict phase memory releases
│  ├─ H3-Optimizations/             External dependency
│  └─ ComfyUI-Spectrum-MiniMax-H3/  External dependency
└─ models/
```

- The top-level `cuda/` directory holds source files for rebuilding the Windows DLL; you do not need to copy or compile it for normal use.
- Keep `example_workflows/*.json` anywhere convenient and drag them into the ComfyUI browser window.

### Reinstalling & Uninstalling

- **Reinstalling** — Stop ComfyUI, move the three kit folders outside the scanned directories, and install all three from the same ZIP. Restart ComfyUI. To repeat the environment check, select `次回、環境を再チェック` in `環境チェック`. ComfyUI normally stores the results in `ComfyUI/user/__h3_planner/`.
- **Uninstalling:** Stop ComfyUI and delete the three kit folders (or restore your backup). Your models and personal workflows remain untouched.

---

<a id="models"></a>
## 2. Model Weights & ComfyUI Launch Flags

### Model Placement Table

Download **your chosen generator (FL2VA or Ref2VA) plus all three shared files** from [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3). Check the publisher's repository for model license terms.

**Model storage** — Allow about 40.1 GB for either FL2VA or Ref2VA with the shared files, or 61.0 GB for both. Leave extra room for ComfyUI, Python and generated videos.

| Role | Required When | Folder (under `ComfyUI/models/`) | Filename (Hugging Face Link) |
|---|---|---|---|
| **FL2VA Generator** | Using FL2VA workflows | `diffusion_models/MiniMax-H3/` | [minimax_h3_fl2va_pruned_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors) |
| **Ref2VA Generator** | Using Ref2VA workflows | `diffusion_models/MiniMax-H3/` | [minimax_h3_ref2va_pruned_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors) |
| **Text/Vision Encoder** | **Always required** | `text_encoders/MiniMax-H3/` | [qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors) |
| **Video VAE** | **Always required** | `vae/MiniMax-H3/` | [minimax_h3_video_vae_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/vae/minimax_h3_video_vae_int8_convrot.safetensors) |
| **Audio VAE** | **Always required** | `vae/MiniMax-H3/` | [minimax_h3_audio_vae_fp32.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/vae/minimax_h3_audio_vae_fp32.safetensors) |

- Drives configured via ComfyUI's `extra_model_paths.yaml` are supported. If your filenames or folders differ, re-select them in the <strong>`モデル選択`</strong> (Model Selection) subgraph (`H3ModelLoaders` inspects VAE headers/dimensions to prevent mixing up Video and Audio VAEs).
- Using different weight formats or generic loaders may bypass parts of the memory savings and invalidate VRAM estimates.

<a id="derivatives"></a>
### Selecting FL2VA and Ref2VA derivatives

- Place video `.safetensors` under `diffusion_models`. Renaming a file does not change its family or format. Re-select moved or renamed files in saved workflows.
- The loaders check the H3 audio/video layout, quantization descriptors and scale shapes. QKV, output projection and both MLP projections in all 50 blocks must use ConvRot INT8 with group size 256. BF16, NVFP4 and variants mixing BF16 into these projections are excluded and rejected on explicit or API selection.
- The two recommended files have identical headers. Family identification uses structured metadata and 256 bytes from each of five tensors. A derivative can retain its parent’s sampled values. This is a family hint, not proof of compatibility or a full integrity check.
- **Unknown or conflicting family hints** allow manual selection in either loader. Check the publisher’s description to choose the correct one. FL2VA `(Auto)` ignores such files. Among identified FL2VA candidates it prefers the recommended path or basename, then a sole candidate. Ref2VA always requires an explicit selection.
- These rules apply to the bundled H3 video loaders. The standard loader itself and the text encoder, VAE and additional LoRA choices are unchanged. Listing a derivative does not guarantee generation, memory estimates or output parity.

**Using PRISM** — Open a Ref2VA example and manually select `Minimax-h3_Singularity_x_10Eros-Max_PRISM_int8.safetensors` in the video model loader. We tested both Kitchen and Spark at 864×480, 124 frames and 20 steps with Spectrum off. Start with the default 2,048 MiB of VRAM headroom. On our test GPU, Planner automatically selected the standard route for both Kitchen and Spark. This was the fastest Planner route for each backend.

GPU splitting and RAM offload also matched stock ComfyUI with the same backend. Leave route selection to Planner in normal use. We used 10,000 MiB of headroom to test Kitchen GPU splitting and restricted the available choices to test Kitchen RAM offload and both alternative Spark routes.

[Tested files](BENCHMARKS.md#derivative-files) · [PRISM test conditions](BENCHMARKS.md#prism)

<a id="launch"></a>
### Launch ComfyUI and reproduce a measurement

For Windows Portable, open PowerShell in the directory containing `python_embeded` and `ComfyUI`. Run **one** command below and refresh your browser after startup.

```powershell
# Standard launch
.\python_embeded\python.exe -s .\ComfyUI\main.py --windows-standalone-build

# Tests with CK attention, including earlier Ref2VA comparisons
.\python_embeded\python.exe -s .\ComfyUI\main.py --windows-standalone-build --use-ck-attention

# Tests with CK attention and fast disk, including long Kitchen offload
.\python_embeded\python.exe -s .\ComfyUI\main.py --windows-standalone-build --use-ck-attention --fast-disk
```

- **Attention backend** — Select Kitchen or Spark for video generation in the planner. The ComfyUI flag `--use-ck-attention` controls the host setting. The flags vary across tests, even for the same model. See [reproduction notes](BENCHMARKS.md#reproduce).
- **RAM estimates** — With no disk flag, ComfyUI checks the model storage path and the planner uses its automatic estimate. `--fast-disk` prioritizes disk-backed loading. Phase-level RAM estimates for FL2VA with images or audio and the PreGate Private Bytes adjustment require this flag along with the other applicable conditions. Overall estimates remain available without it. `--disable-fast-disk` takes precedence.

<a id="runtime-check"></a>
### Startup checks

1. All bundled workflows use DynamicVRAM for Qwen. Look for `DynamicVRAM support detected and enabled` in the startup log. If missing, remove `--disable-dynamic-vram`, `--highvram`, `--gpu-only` and `--novram`, restart and check for `comfy-aimdo` initialization errors. Tests ran without `--cpu-vae`.
2. The final layer loads `torch/lib/cublasLt64_13.dll` from the PyTorch installation used by ComfyUI. Check the CUDA build and DLL with the command below. Expect a 13.x build and `True`.

```powershell
.\python_embeded\python.exe -s -c "import pathlib, torch; print(torch.version.cuda, (pathlib.Path(torch.__file__).parent / 'lib' / 'cublasLt64_13.dll').is_file())"
```

---

<a id="references"></a>
## 3. Working with Inputs (FL2VA, Ref2VA, Audio Guide & LoRAs)

### 3-1. FL2VA (Text-Only or First/Last Frame Anchoring)

Use **FL2VA** when generating from text alone or locking the exact opening and/or closing frame:

- Open [h3_spark_spectrum_off_ui.json](../example_workflows/h3_spark_spectrum_off_ui.json) (or the Kitchen / Spectrum variants).
- Leave <strong>`先頭画像（任意）`</strong> (First Frame) and <strong>`末尾画像（任意）`</strong> (Last Frame) set to `(なし)` for text-to-video, or choose an image in either or both slots. Switch back to `(なし)` or disable `use_image` when no longer needed.

### 3-2. Ref2VA (Character, Scene & Motion References)

For Ref2VA alone, open the [image workflow](../example_workflows/h3_ref2va_image_ui.json) or the [streaming video workflow](../example_workflows/h3_ref2va_stream_auto_ui.json). Select the Ref2VA weights in <strong>`モデル選択 ・ Ref2VA`</strong>. You do not need FL2VA.

#### Prompt Tagging & Media Rules

- **Images (up to 9):** Reference active image slots as `<Picture 1>`, `<Picture 2>`, etc. (only the first frame of each image input is used).
  - With one image, try `The person in <Picture 1> walks along a river.`
- **Videos (up to 3):** Reference active video slots as `<Video 1>`, `<Video 2>`, `<Video 3>`.
  - Example: `The person in <Picture 1> walks along the river like the subject in <Video 1>.`
- **Separate Numbering:** Active images and active videos are numbered **independently starting at 1**, skipping empty slots. At least one reference image or video must be active.
- **Clip Format:** Supply **24 fps clips with at least 5 frames** (convert other frame rates to 24 fps beforehand). **Audio tracks inside reference videos are ignored**—use the separate Audio Guide node for audio conditioning.
- **Image Sizing (`ref_image_size`):** `match` (default) scales down oversized reference images to match the output pixel area without upscaling small images. `max` allows up to a 2048 px short edge and increases memory usage.

#### Choosing Between the Two Ref2VA Video Modes

| Feature | Streaming Video Mode (Recommended)<br>[h3_ref2va_stream_auto_ui.json](../example_workflows/h3_ref2va_stream_auto_ui.json) | Frame-Batch Mode<br>[h3_ref2va_video_ui.json](../example_workflows/h3_ref2va_video_ui.json) |
|---|---|---|
| **Pack Node** | `H3StreamReferencePack` (`参照パック ・ 動画を1本ずつ処理`) | `H3ReferencePack` (`参照パック ・ 画像最大9枚／動画最大3本`) |
| **Wiring** | Connect `Load Video` (`VIDEO` output) directly to `ref_video_1..3` (no decomposition node) | `Load Video` → `GetVideoComponents` (`IMAGE` batch) → `ref_video` |
| **System RAM Impact** | **Low** — reads and encodes clips sequentially one at a time | **Very High for large clips** — ComfyUI expands full float32 RGB batches in RAM before the planner runs (~14.9 GiB per 2560×1440 362f clip; ~44.7 GiB for three) |
| **Auto Reference Width Fitting** | **Yes** (`auto_reference_width`) | No (trim and downscale clips manually beforehand) |

<a id="stream"></a>
### 3-3. Streaming Large Video References & Auto Width Selection

Validated against ComfyUI 0.49.0's video decoder:

1. Open [h3_ref2va_stream_auto_ui.json](../example_workflows/h3_ref2va_stream_auto_ui.json), pick a local 24 fps clip (`>= 5` frames) in `Load Video`, and mention `<Video 1>` in the prompt.
2. To add a second or third clip, duplicate `Load Video` and wire its `VIDEO` output directly to `ref_video_2` or `ref_video_3`.
3. Keep the example's dual connection intact: **connect the exact same `H3StreamReferencePack` output to both the Planner and the Ref2VA generation subgraph**, and pass the Planner's `EXECUTION_PLAN`, `WIDTH`, `HEIGHT`, and `FRAMES` into the subgraph.
4. Pre-queue numbers exclude reference media. Once queued, the planner inspects frame counts (which takes a moment on long clips) and writes the chosen internal reference dimensions and pre-step-1 VRAM check to <strong>`判定レポート`</strong> (`H3 Plan Report View`).

| `H3StreamReferencePack` Control | Default | Behavior |
|---|---|---|
| `auto_reference_width` | **ON** in example<br>(OFF on newly added nodes) | Keeps output resolution/duration and clip counts fixed while searching downward in **32 px steps** for the widest shared reference width cap that fits your VRAM budget. |
| `video_width_limit` | `0` (advanced) | `0` = no manual cap. A multiple of 32 caps the maximum width (even when auto mode is enabled), preserving approximate aspect ratio. |
| `video_frame_limit` | `0` (advanced) | `0` = stock duration handling. Values `>= 5` cap how many leading frames are processed (aligned to `17k + 5`). |

> **Content Note:** Shrinking reference width or trimming frames can change generated visuals and audio. For stock internal sizing and duration, set `auto_reference_width` to **OFF** and keep both `video_width_limit` and `video_frame_limit` at **`0`**.

#### Handling a Pre-Step-1 Stop & `video_width_limit` Retry Advice

Even when a plan fits your nominal budget, live free VRAM can dip before sampling starts. If free VRAM remains insufficient after clearing unused cache right before step 1 while `auto_reference_width` is active, the stop message may suggest a narrower width such as `video_width_limit=608`:

- **To keep full reference width:** Close other GPU-using apps and queue again without changing settings.
- **To accept narrower references:** Enter the suggested number (e.g., `608`) into `video_width_limit` under the streaming pack's advanced settings and queue again (reset to `0` later to restore automatic sizing).
- Suggestions are single-point estimates based on live free memory and do not guarantee completion; the planner never modifies widgets or retries automatically.

### 3-4. Audio Guide & Additional LoRAs

- **Audio Guide (`音声ガイド`, optional):**
  - The guide strongly influences speech content and timing. Select a guide file and enable `use_audio` to show `音声の開始フレーム` in the planner. Frame `0` is the start of the video.
  - The planner warns when the encoded duration exceeds **15 seconds**. It blocks input longer than **30 seconds** after queuing, before encoding.
  - To save memory during encoding, trim the file before loading it. This can change the output. [How guide length affects memory](#audio-guide-memory)
- **Additional LoRA Stack (`追加LoRA`, up to 10 slots):**
  - Slots `lora_01` through `lora_10` run in order. Strength ranges from `-4.0` to `4.0`. Empty slots and zero strength are skipped.
  - Distilled LoRAs are selectable. The list also contains files for other models. Check the target model and set the strength, step count and sampler manually. Selecting a LoRA does not switch sampling settings. Some adapters require a dedicated schedule or implementation.
  - Test with all slots set to `(なし)` first. Extra LoRA memory is not included in VRAM estimates, and incompatible weight-shape patches halt before sampling.

---

<a id="planner"></a>
## 4. Reading the Planner UI & Parameter Reference

> **Note on UI Language:** The interactive Planner card and example workflow node titles display Japanese labels in ComfyUI. Use the reference tables below to map every screen label directly.

<img src="images/planner.png" width="420" alt="Planner showing an estimated VRAM budget, physical RAM use and the selected Spark route.">

This screenshot shows one configuration. VRAM and physical RAM estimates can vary with the memory allocator and launch options, even at the same resolution and frame count.

### Status Colors & Two-Stage Checking

1. **Before queuing (`実行前の概算`)** — FL2VA estimates use workflow settings and exclude the audio guide. Ref2VA shows `判定待ち` until the files can be checked.
2. <strong>Execution verdict (`実行時の判定`):</strong> Recomputed after queuing with exact prompt tokens, reference dimensions, and audio length, plus live NVML free-VRAM checks before heavy stages. Full details appear in <strong>`判定レポート`</strong> (`H3 Plan Report View`).

**Increasing duration with Spark** — Open `計算の内訳` to check the largest phase and selected route. Saving the video can dominate a short run. Sampling can dominate a longer one. The estimated peak can decrease if the planner switches to GPU splitting or RAM offload.

With `cudaMallocAsync`, 20 steps, no first or last frame and no audio guide, the planner accounts for memory reuse in each phase. Ref2VA packs are eligible. Below 12,288 packed rows, ComfyUI uses dense attention even when Spark is selected. [Compare resolutions and budgets](RESULTS.md#spark-phases) For image inputs see [FL2VA memory estimates](#fl2va-memory). For audio, see [estimates after queuing](#audio-guide-memory).

**Why Kitchen estimates vary at the same resolution** — Planner counts the rows used by video, text and reference inputs together. When PyTorch reports `cudaMallocAsync` and the total is below 43,126 rows, Planner accounts for memory reuse observed on small inputs. This is automatic. Other or unknown allocators keep the previous estimate.

<a id="kitchen-stock"></a>

**Long clips on the standard Kitchen route** — The sampler retains data from earlier steps. Planner estimates step 1 and later steps separately, then checks the largest phase of the whole job, including input processing and saving. At 1376×768 and 362 frames, we measured 11,224 MiB at step 1 and up to 11,352 MiB later.

The same calculation applies to shorter clips. It requires FL2VA, 20 steps, `res_multistep`, Spectrum off, `cudaMallocAsync`, the FinalLayer preflight and streaming output. It covers **up to 362 frames**. Above the 133,998 rows used for calibration, Planner extrapolates for up to 3,600 spatial tokens per frame (the area of 2560×1440), counting all image, audio and text rows. The standard route completed at 139,922 rows (1536×864, 362 frames). Its estimate at 2560×1440 and 362 frames is theoretical. Image inputs require the bundled Qwen memory controls (W2). Audio inputs require the [guide release path](#audio-guide-memory). Outside these conditions Planner falls back to its previous estimate. This can cause a jump in the estimate without automatically blocking the job. [Measurements](RESULTS.md#kitchen-long)

<a id="kitchen-tiled"></a>

**Kitchen RAM offload** automatically transfers up to 2,048 rows to pinned RAM while computing the next batch. Output projection still processes up to 4,096 rows in order. Other offload configurations keep sequential transfers. No new setting is required. The budget estimates and the priority of the standard and GPU split paths stay the same. [Measurements and requirements](RESULTS.md#kitchen-offload)

**Comparing speed** — Use the same input, keep other GPU activity as similar as possible and time the full run through saving. At 2560×1440 and 362 frames, the current implementation ran attention faster in the first three layers of step 1 but took 3.6% longer for the full video. Both methods produced identical MP4 files at the same observed peak VRAM. [Follow-up measurements](RESULTS.md#kitchen-transfer-timing)

**GPU splitting and RAM offload for long clips** — Under the same conditions as the standard route above, inputs over 133,998 rows with no images or audio guide use a separate estimate for tiled attention. It accounts for where the output buffer lives and includes a 32 MiB allowance for allocation variability. The 512 MiB safety margin and user headroom still apply separately.

For example, 16,375 MiB total minus 2,048 MiB headroom and 512 MiB leaves 13,815 MiB. At 2560×1440 with 44 text tokens, the split route fits at 311 frames (13,216 MiB). At 328 frames it exceeds the budget by 9 MiB (13,824 MiB), so Planner selects RAM offload. At 362 frames the estimates are 34,816 MiB for standard Kitchen, 15,104 MiB for GPU splitting and 9,824 MiB for RAM offload. Only RAM offload fits. It completed all 20 steps with a dedicated VRAM peak of 9,796 MiB. The switch depends on the input and budget. [Route tests](RESULTS.md#kitchen-tiled) · [Completed runs](RESULTS.md#kitchen-full)

For example, a 3,584 MiB estimate for FL2VA at 864×480 takes 6,144 MiB of the budget after the 512 MiB margin and default 2,048 MiB headroom. A live free-memory check can still stop the run. [Measurements and scope](RESULTS.md#kitchen-small)

| Color | Meaning | Action |
|---|---|---|
| **Green** | Within VRAM budget (`VRAM予算内です`) | Ready to queue. |
| **Yellow** | Caution or pending input | Before queuing, Ref2VA waits for the files and audio estimates exclude the guide. Even after queuing, Ref2VA can stay yellow (`未較正`) within budget. Check `判定レポート` for the reason, any headroom warning and whether execution stopped. |
| **Red** | Over budget / Blocked (`VRAM予算を…超過` / `停止`) | Execution is blocked. Check the two non-destructive fit suggestions (`解像度を維持` = keep resolution, `尺を維持` = keep duration) or read `判定レポート`. |
| **Grey** | Cannot evaluate | ComfyUI is in CPU mode or total GPU VRAM could not be queried. |

When a request exceeds the budget, choose what to keep. In this example, the planner suggests 243 frames to keep 2560×1440, or 2080×1184 to keep all 362 frames. It leaves the settings unchanged.

<img src="images/budget.png" width="590" alt="The request exceeds the VRAM budget by 2.26 GiB. The planner suggests a shorter clip or a lower resolution.">

The suggested settings also depend on the estimates for your system.

### Planner Controls (Japanese UI Label ⇔ Internal Parameter)

Use `詳細設定を開く` for VRAM headroom and unavailable-memory checks. The audio offset appears when a guide is active, independently of this button.

| Japanese UI Label | Parameter Name | Example Default | Description |
|---|---|---|---|
| `縦横比` | `aspect_ratio` | `16:9` | `1:1`, `5:4`, `4:3`, `3:2`, `16:10`, `16:9`, `2:1`, `21:9`, `2.39:1` |
| `解像度の倍率` | `resolution_scale` | `1.00` | `0.50`–`4.00` (step `0.05`) over a 480 px base short edge; rounded to multiples of 32 |
| `縦向き` | `portrait_mode` | `OFF` | Swaps width and height for portrait video |
| `フレーム数` | `frames` | `124` | Must follow **`17k + 5`** (see table below) |
| `計算方式` | `backend` | `Spark` or `Kitchen`, depending on the workflow | You choose the backend. The planner chooses a memory route within it. |
| `Spectrum高速化` | `spectrum_enabled` | `ON` only in the two Spectrum ON examples | Predicts some steps. RAM use may increase and output may change. |
| `サンプラー` / `ステップ数` | `normal_sampler` / `normal_steps` | `res_multistep` / `20` | Standard baseline is 20 steps |
| `残しておくVRAM（MiB）` | `user_headroom_mib` | `2048` (advanced) | VRAM reserved for OS/other apps (0–32,768 MiB, step 256) |
| `VRAMの余白を確保` | `use_user_headroom` | `ON` (advanced) | When OFF, `user_headroom_mib` is not subtracted from budget |
| `空きVRAMを取得できないときも続行` | `allow_without_live_check` | `OFF` (advanced) | Proceeds only when NVML cannot read free VRAM (does not bypass real shortages) |
| `音声の開始フレーム` | `audio_guide_frame_idx` | `0` (shown with an active guide) | Start frame for the guide |

### Valid Frame Counts (`17k + 5` at 24 fps)

Choose one of 212 lengths using **`17 × k + 5`** with k from 0 to 211. The largest valid value under the 3,600-frame limit is 3,592. The planner still warns above **362 frames**. Longer runs tested memory use and output parity. We did not assess visual quality or motion stability at those lengths.

| `k` | `frames` | Duration at 24 fps | Typical Use |
|---:|---:|---:|---|
| 0 | **5** | ~0.21 s | Minimum length |
| 3 | **56** | ~2.3 s | Quick smoke test |
| 5 | **90** | ~3.8 s | Short shot |
| 7 | **124** | **~5.2 s** | **Default in all 7 example workflows** |
| 10 | **175** | ~7.3 s | Medium clip |
| 11 | **192** | ~8.0 s | 8-second clip |
| 14 | **243** | ~10.1 s | 10-second clip |
| 17 | **294** | ~12.3 s | Extended clip |
| 20 | **345** | ~14.4 s | Default when adding a new planner node |
| 21 | **362** | **~15.1 s** | Usual validation reference |
| 105 | **1,790** | ~74.6 s | Tested with Spark at 224×224 |
| 211 | **3,592** | ~149.7 s | Tested with Spark at 224×224 |

### VRAM Budget, Attention Routes & RAM Metrics

- **VRAM Budget:** `Total GPU VRAM − user_headroom_mib (default 2,048 MiB) − estimation_margin_mib (512 MiB)`. Required VRAM is the **maximum across workflow phases**, not their sum.
- **Kitchen route order**<br>
  `Standard` → `GPU split` → `RAM offload`. Standard uses ComfyUI MiniMax attention on all heads at once and retains the Qwen and decode memory optimizations. Both split paths process 28 of 56 heads at a time. The output buffer uses 14,336 bytes per row on the GPU or in pinned RAM.<br>
  The planner compares whole-workflow peaks and uses the first route that fits. Open `計算の内訳` to compare estimates. For standard Kitchen it estimates the largest concurrent allocation across quantization, output reordering and projection. The estimates may be equal if another phase dominates. If no route fits or a live check finds insufficient free VRAM, the run stops. The route stays fixed during generation.
  At 2560×1440 and 124 frames on the test GPU, default headroom selected standard for FL2VA and GPU split for Ref2VA. [See the three routes and test conditions](BENCHMARKS.md#kitchen-routes).
- **Spark Route Order:** `Standard` (`標準`) → `GPU 4-way split` (`GPU内で分割`) → `Host RAM offload` (`RAM退避`). The first compatible route within budget (up to the 450,000-row split limit) is chosen. Even when `Standard` Spark wins, Qwen VBAR and phase release optimizations remain active.

<a id="ram-estimates"></a>

### Reading the RAM estimates

**RAM概算（ComfyUI）** estimates peak physical memory usage (Working Set), including shared pages. **Private Bytes（別指標）** under**計算の内訳**estimates peak private commit, including pages outside physical memory. **The metrics overlap. Do not add them.** Allow room under the Windows commit limit and check your page file settings.

When phase estimates are available, the first number is Working Set and the second is Private Bytes. Read the maximum of each column independently. Do not sum the rows.

**Preparing a long video** — The final layer self-test (PreGate) allocates GPU memory that can temporarily raise Private Bytes on Windows. With fast disk and phase estimates enabled, preparation shows the larger of the cold self-test estimate and other preparation work. Cached or deferred tests can lower the observed peak.

Working Set can drop during a long run while pinned transfer buffers remain usable. Size your system for the peak across the entire run, including saving. [PreGate and Working Set measurements](RESULTS.md#pregate-private)

| Phase | Main contributors |
|---|---|
| Preparation | Weight loading, text and vision processing, and Ref2VA inputs known after queueing |
| Step 1 | Model, route workspace, RAM offload and the first CPU history slot for Spectrum |
| Later steps | Workspace growth and CPU history up to the configured slot count |

Kitchen offload counts toward both metrics. Spark offload counts toward Working Set and system commit but is excluded from process Private Bytes. Offload and history are already included.

Estimates use cold starts on Windows. Automatic storage selection uses the RAM-backed preparation estimate, which can overstate usage if ComfyUI loads from disk. Caches, resident weights and extra LoRAs can change the peaks. Outside the phase model's scope, the planner still shows an overall estimate.

The displayed RAM estimates do not influence routing or stop decisions. A separate check reads available system RAM before step 1. [Accuracy and scope](RESULTS.md#ram-phases) · [Kitchen VRAM estimates](RESULTS.md#kitchen-estimates)

<a id="ref2va-memory"></a>

### How Ref2VA references affect memory

Connect at least one image or video. The limits are nine images and three videos. Queue the workflow to include references in the estimate, then check the reference dimensions and the preparation and sampling figures under `計算の内訳`.

- **Images.** Shared CPU storage counts once. Separate decoded copies of the same file count separately.
- **All frames in RAM.** A 2560×1440 clip with 362 frames takes about 14.9 GiB as RGB FP32 tensors. Three such clips take about 44.7 GiB for the input frames alone, regardless of compressed file size.
- **Streaming.** Reading one clip at a time limits the resize workspace to the largest operation. Qwen still processes sampled frames and reference tokens across inputs. Doubling the number of videos need not double the peak.

The resize workspace is already included in preparation. Automatic sizing retains the existing selection rule and computes the execution plan at the selected dimensions. Match both reference order and internal dimensions when comparing outputs.

[Scope and measurements](BENCHMARKS.md#ref2va-method) · [Results by input count](RESULTS.md#ref2va-inputs)

<a id="audio-guide-memory"></a>

### FL2VA audio guides and memory

Select a guide file and enable `use_audio` to show `音声の開始フレーム` in the planner. Frame `0` is the start of the video. Check the input and usable durations in the report after queuing. An input of exactly 30 seconds passes the length check. One extra sample blocks encoding. The planner still checks the VRAM budget and current free memory.

For example, a 30-second clip starting at frame 24 (one second) in a 124-frame video supplies **4.175 seconds** of conditioning. The audio VAE processes all 30 seconds before trimming the latent. A later start reduces the usable duration but leaves the encoder workload unchanged.

- **To reduce memory use**, trim the input file if audio encoding sets the peak. Trimming can change the result. If sampling or video export sets the peak, shortening the audio may have little effect.
- **Phase estimates** apply with or without first and last images. Use the bundled FL2VA workflow with Qwen W2, PreGate, conditioning cleanup, streaming save, `cudaMallocAsync`, 20 `res_multistep` steps, Spectrum off and one mono or stereo input. Per-phase RAM reporting also requires `--fast-disk`. Preparation includes audio encoding, so the two peaks overlap.

Other configurations use the general estimate. Ref2VA reference audio is a separate input.

[Audio guide measurements](RESULTS.md#audio-guide) · [Test method](BENCHMARKS.md#audio-guide-method)

<a id="fl2va-memory"></a>

### Memory with a first or last frame in FL2VA

Choose either or both optional images in the bundled FL2VA workflow. The number and dimensions of the images affect the estimates.

- **Before queuing**, Planner assumes an RGB image at the output dimensions for each input.
- **After queuing**, Planner uses the CPU storage size of each loaded tensor when available. Two inputs sharing the same allocation count once. Two copies loaded separately count twice, even when they come from the same file.
- **VRAM** depends on when allocations overlap. Qwen processes text and images together. The image VAE processes one image at a time, so a second image does not simply double peak usage.

The image profile applies with the bundled W2 memory control, vision cleanup, PreGate and streaming save, `cudaMallocAsync`, 20 `res_multistep` steps, and Spectrum off. If you also use audio, the [audio guide requirements](#audio-guide-memory) apply. **Per-phase RAM estimates with images also require ComfyUI's `--fast-disk` launch option.** Other configurations still show overall estimates. The RAM estimate does not decide whether a run can start.

[Measurements](RESULTS.md#fl2va-frames) · [Scope and test method](BENCHMARKS.md#fl2va-method)

- **Comparing outputs** — Match the model, inputs, seed, backend, Spectrum setting, step count and sampler. For Kitchen, also record the Comfy Kitchen version and H3-Optimizations commit. [Reproducibility settings](BENCHMARKS.md#reproduce). For a repeatable comparison, set the seed control (`シード`) from `randomize` to `fixed` and enter the same seed in both runs. All seven examples randomize the seed by default.

---

<a id="troubleshooting"></a>
## 5. Troubleshooting by Symptom

| Symptom | Likely Cause | Fix |
|---|---|---|
| **Red / Missing nodes when opening a workflow** | Wrong folder nesting, missing external nodes, duplicate nodes, or missing Python wheels | 1. Ensure `H3-Sampling-Planner`, `H3ModelLoaders`, and `ComfyUI-H3-Adaptive-VRAM` sit directly under `ComfyUI/custom_nodes/`<br>2. Confirm `H3-Optimizations` and `ComfyUI-Spectrum-MiniMax-H3` are installed<br>3. Move duplicate folders outside `custom_nodes/` and check the **first `ImportError`** in the console log |
| **Qwen VBAR W2 stops** | DynamicVRAM disabled or initialization failed | [Check startup flags and logs](#runtime-check) and use the official `comfy-aimdo` package in the same environment. |
| **Missing `cublasLt64_13.dll`** | Missing DLL or incompatible PyTorch build | [Check the DLL](#runtime-check) in ComfyUI’s Windows CUDA 13 build of PyTorch. |
| **Spectrum ON API error** | Duplicate or incompatible copies | [Check Spectrum placement and version](#spectrum-install) and restart. |
| **Red model loader node (`モデル選択`)** | Weight file missing, renamed, or wrong VAE selected | Verify the 4 files in the [Model Placement Table](#models) and re-select your filenames in the dropdowns. |
| **Queue finishes immediately with "Success" but no MP4** | Planner halted downstream execution safely due to VRAM budget or live free-VRAM shortage | Read the red banner on the Planner node and the full stop message in <strong>`判定レポート`</strong> (`H3 Plan Report View`). Close GPU apps or reduce resolution/frames. |
| **Stopped before step 1 in streaming Ref2VA** | Live free VRAM dropped below the step-1 threshold | Close other GPU apps and re-queue, or enter the suggested `video_width_limit` value into `H3StreamReferencePack` advanced settings. |
| **Huge RAM spike / freeze in `h3_ref2va_video_ui.json`** | ComfyUI expanded full video frame batches into float32 RGB RAM | Switch to [h3_ref2va_stream_auto_ui.json](../example_workflows/h3_ref2va_stream_auto_ui.json) or pre-trim/downscale your clips. |
| **Audio guide stops execution** | Audio exceeds 30 seconds or full-clip encoding exceeds VRAM | Trim the audio file to `<= 15 s` (hard maximum `30 s`) before loading. |
| **Compatibility, DLL or memory release errors** | Mixed versions across the 3 folders or stale cached self-test | Stop ComfyUI, replace all 3 folders as a matching set, restart, and click <strong>`次回、環境を再チェック`</strong> under `環境チェック` (cache dir: `ComfyUI/user/__h3_planner/`). |

### Before sharing an MP4

MP4 files saved by this kit can include your prompt and workflow. Check the metadata for private information before sharing a video.

To omit this information from future exports, close ComfyUI and append `--disable-metadata` to your usual launch command. For example, on Windows Portable, run the following command.

```powershell
.\python_embeded\python.exe -s .\ComfyUI\main.py --windows-standalone-build --disable-metadata
```

This option leaves existing videos unchanged. If necessary, remove the metadata from a copy before sharing it.
