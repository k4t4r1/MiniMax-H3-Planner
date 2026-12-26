<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/h3-planner-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/images/h3-planner-light.svg">
    <img alt="MiniMax H3 Planner — A memory-planned video &amp; audio workflow kit for ComfyUI." src="docs/images/h3-planner-light.svg" width="640">
  </picture>
</p>

# MiniMax H3 Planner v1.0.0

**Generate video with audio in ComfyUI using MiniMax H3.** Pick a resolution and duration to see estimated VRAM and system RAM usage. If the request exceeds your GPU budget, the planner suggests settings that may fit.

[日本語](README.md) · [User Guide (Setup, Settings & Troubleshooting)](docs/GUIDE_EN.md) · [Full Results](docs/RESULTS.md) · [Stock vs. Kit Benchmarks](docs/BENCHMARKS.md) · [Contributing & Build](CONTRIBUTING.md) · [License & Notices](NOTICE.md)

## What the planner does

- **Suggests settings that fit.** When possible, the planner offers a shorter clip at the same resolution or a lower resolution at the same duration. It includes the actual reference media and audio guide after you queue the workflow and checks free VRAM before memory-intensive operations.
- **Chooses a memory route for either backend.** You choose Kitchen or Spark. Within that backend, the planner tries standard attention, a GPU split and then RAM offload. It picks the first eligible route within the VRAM budget.
- **Streams reference clips.** Ref2VA can load one clip at a time and adjust the reference width in 32-pixel increments while keeping the output resolution and duration fixed. Resizing references may change the result.

<p align="center">
  <img src="docs/images/planner-spark-ram.png" width="660" alt="The planner selects Spark with RAM offload. Estimated VRAM is 11.25 GiB of a 13.49 GiB budget, leaving 2.24 GiB.">
  <br>
  <sub>For this 15-second clip at 2560×1440, the planner selects Spark with RAM offload to fit the VRAM budget. Pre-run estimates vary with the memory allocator and launch options.</sub>
</p>

## Before you install

**For Windows x64 with an NVIDIA GPU.** You can leave ComfyUI and the external nodes unchanged.

**The examples require DynamicVRAM and a Windows CUDA 13 build of PyTorch.** See [startup checks](docs/GUIDE_EN.md#runtime-check).

| Item | Guidance |
|---|---|
| [Test system](docs/GUIDE_EN.md#setup) | ComfyUI 0.49.0, Python 3.13.14, PyTorch 2.14.1+cu130, Comfy Kitchen 0.2.44, RTX 4070 Ti SUPER (16 GB) |
| VRAM | **16 GB describes our test GPU.** Requirements vary with resolution, duration, references and the execution route. Compatibility and bitwise agreement on other GPUs and drivers remain unverified. |
| System RAM | We recommend at least 32 GB, or 64 GB with enough pagefile space for high resolution, RAM offload or video references. Peak working set ranged from 24.9 to 33.4 GiB in [42 kit runs](docs/RESULTS.md#memory). |

**Model storage** — Allow about 40.1 GB for either FL2VA or Ref2VA with the shared files, or 61.0 GB for both. Leave extra room for ComfyUI, Python and generated videos.

## Generate your first video

### 1. Install both external nodes

Stop ComfyUI. Install these packages in `ComfyUI/custom_nodes/`. **All seven examples need both packages, even with Spectrum off.** Download them and the model weights separately.

- [H3-Optimizations (tested `main` revision `cbb2ff0`)](https://github.com/Zironic/H3-Optimizations/tree/cbb2ff0b42c35b787de309932528333d1dd86f43) · [Download the tested ZIP](https://github.com/Zironic/H3-Optimizations/archive/cbb2ff0b42c35b787de309932528333d1dd86f43.zip)
- [ComfyUI-Spectrum-MiniMax-H3](https://github.com/xmarre/ComfyUI-Spectrum-MiniMax-H3/tree/7df883bb2361b7884ad789e97effd1dc37c8963a) (tested with 0.2.30, `7df883b`) · [Download the tested ZIP](https://github.com/xmarre/ComfyUI-Spectrum-MiniMax-H3/archive/7df883bb2361b7884ad789e97effd1dc37c8963a.zip) · [Check the version and troubleshoot](docs/GUIDE_EN.md#spectrum-install)

Use the linked H3-Optimizations ZIP. The [next change, `f195ca4`](https://github.com/Zironic/H3-Optimizations/commit/f195ca494c876007ad7fa04561c30af49ed2b0c2), kept the version number but changed how some native INT8 paths quantize V under `Lower VRAM (slower)`. A separate scale per chunk can change rounding and break bitwise agreement. [Installation and verification](docs/GUIDE_EN.md#h3-optimizations)

### 2. Copy the three kit folders

Extract the ZIP. Copy the three folders **inside** [`custom_nodes/`](custom_nodes/) directly into `ComfyUI/custom_nodes/`. Each should contain `__init__.py` at its top level. If folders with the same names already exist, move them outside `custom_nodes/` first.

Keep the extracted kit for the workflows in `example_workflows/` and the guides in `docs/`.

```text
ComfyUI/
├─ custom_nodes/
│  ├─ H3-Sampling-Planner/          ← Kit package (1/3): Planner UI, execution & streaming export
│  ├─ H3ModelLoaders/               ← Kit package (2/3): Role-checked model loaders & 10-slot LoRA stack
│  ├─ ComfyUI-H3-Adaptive-VRAM/     ← Kit package (3/3): Qwen VBAR window & phase memory release
│  ├─ H3-Optimizations/             ← Installed separately in Step 1
│  └─ ComfyUI-Spectrum-MiniMax-H3/  ← Installed separately in Step 1
└─ models/
```

### 3. Choose a video model and install the shared weights

Download one generator and the three shared files from [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3). Install five files if you want both generators. Each filename below links to its download page.

| Role | Purpose | Target Folder (under `ComfyUI/models/`) | Filename |
|---|---|---|---|
| **Generator (pick one or both)** | Text or first/last frame (**FL2VA**) | `diffusion_models/MiniMax-H3/` | [`minimax_h3_fl2va_pruned_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors) |
| **Generator (pick one or both)** | Image/video references (**Ref2VA**) | `diffusion_models/MiniMax-H3/` | [`minimax_h3_ref2va_pruned_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors) |
| **Shared (required)** | Qwen3-VL text/vision encoder | `text_encoders/MiniMax-H3/` | [`qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors) |
| **Shared (required)** | Video VAE | `vae/MiniMax-H3/` | [`minimax_h3_video_vae_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/vae/minimax_h3_video_vae_int8_convrot.safetensors) |
| **Shared (required)** | Audio VAE | `vae/MiniMax-H3/` | [`minimax_h3_audio_vae_fp32.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/vae/minimax_h3_audio_vae_fp32.safetensors) |

<details>
<summary>Using a derivative checkpoint</summary>

Place the video model’s `.safetensors` file in `ComfyUI/models/diffusion_models/`. The loaders inspect the file contents and require **ConvRot INT8 (group size 256)** for all 200 target projections. You can keep the original filename.

- If the family is unclear, both loaders list the file. Select it manually in the loader recommended by the publisher. FL2VA `(Auto)` skips ambiguous files. Ref2VA always requires manual selection.
- We manually selected **PinkCherry v1.8 Hybrid** in FL2VA and **DaSiWa V5XS** and **Singularity × 10Eros Max PRISM INT8** in Ref2VA. Appearing in both lists does not establish compatibility with both workflows.
- Compatibility varies across 10Eros Max files. All 200 target projections in PRISM used ConvRot INT8. The loaders excluded a separate [mixed 10Eros Max FL2VA checkpoint](docs/BENCHMARKS.md#derivative-files) before loading because 30 projections used BF16.
- BF16, NVFP4 and checkpoints with BF16 among the target projections are unsupported. This restriction applies to the video model only.

[Selection rules](docs/GUIDE_EN.md#derivatives) · [Tested files and measurements](docs/BENCHMARKS.md#parity)

</details>

### 4. Start ComfyUI

For Windows Portable, open PowerShell in the folder containing `python_embeded` and `ComfyUI`. Start with the standard command.

```powershell
.\python_embeded\python.exe -s .\ComfyUI\main.py --windows-standalone-build
```

Look for `DynamicVRAM support detected and enabled` in the startup log, then reload the browser. Choose Kitchen or Spark in the planner (`計算方式`).

To reproduce a measurement, follow the [launch examples for each test](docs/GUIDE_EN.md#launch). Recent long Kitchen runs used `--use-ck-attention --fast-disk` even for FL2VA. FL2VA phase-by-phase RAM estimates with images or an audio guide also require `--fast-disk`.

### 5. Load an example and queue it

Drag a JSON file below into ComfyUI. All three start at **864×480, 124 frames (about 5.2 seconds), 20 steps, Spark, Spectrum off**.

| Model and input | Workflow | First test |
|---|---|---|
| FL2VA with text | [Standard generation](example_workflows/h3_spark_spectrum_off_ui.json) | Leave both image inputs empty. Try `A woman walks along a river at sunset. The camera follows from the side.` |
| Ref2VA with an image | [Image reference](example_workflows/h3_ref2va_image_ui.json) | Choose an image of a person in the first slot. Try `The person in <Picture 1> walks along a river at sunset.` |
| Ref2VA with a clip | [Streaming video](example_workflows/h3_ref2va_stream_auto_ui.json) | Choose one local 24 fps clip with at least five frames. Try `A person walks with the movement shown in <Video 1>.` |

Check the generator and shared files under `モデル選択`. Enter a prompt in `プロンプト` and queue the workflow. Audio guides and additional LoRAs are optional. Find the MP4 with audio under `ComfyUI/output/`.

For a repeatable comparison, set the seed control (`シード`) from `randomize` to `fixed` and enter the same seed in both runs. All seven examples randomize the seed by default.

## Choose an attention backend and workflow

| Setting | When to use it |
|---|---|
| **Spark** | Try this first, especially for long or high-resolution videos. It reduces attention work in eligible layers. |
| **Kitchen** | Use full attention when you want Kitchen as the reference. Video and audio may differ from Spark. |
| **Spectrum** | An optional speed setting for either backend. It predicts some steps and can change output and RAM use. Start with it off. |

| Task | Workflow |
|---|---|
| FL2VA with text or first/last frames | [Spark](example_workflows/h3_spark_spectrum_off_ui.json) · [Kitchen](example_workflows/h3_kitchen_spectrum_off_ui.json) |
| FL2VA with Spectrum acceleration | [Spark + Spectrum](example_workflows/h3_spark_spectrum_on_ui.json) · [Kitchen + Spectrum](example_workflows/h3_kitchen_spectrum_on_ui.json) |
| Ref2VA with still images | [Image references](example_workflows/h3_ref2va_image_ui.json) |
| Ref2VA with long clips or multiple inputs | [Stream one clip at a time](example_workflows/h3_ref2va_stream_auto_ui.json) |
| Ref2VA with short, low-resolution clips | [Expand all frames in RAM](example_workflows/h3_ref2va_video_ui.json) |

- **Additional LoRAs** can include distilled LoRAs. Set strength, steps and sampler manually according to the publisher’s instructions.
- **Ref2VA** accepts up to nine images and three clips. Use `<Picture 1>` and `<Video 1>` in the prompt. Clips must be at 24 fps with at least five frames. Reference clip audio is ignored. [Reference setup](docs/GUIDE_EN.md#references)

## Memory and output comparisons

We measured ComfyUI process peaks on an RTX 4070 Ti SUPER running ComfyUI 0.49.0 at 24 fps with 20 steps and Spectrum off. Allow room for other applications and the display.

Output comparisons use matching backends and inputs. [Measurement and reproduction notes](docs/BENCHMARKS.md#reproduce)

### Three Kitchen routes, identical output

**At 2560×1440 and 124 frames, all three routes matched stock ComfyUI with Kitchen bit for bit on both models.** Each cell shows peak dedicated VRAM and elapsed time. The standard route uses unsplit Kitchen attention while keeping the kit’s other memory optimizations.

| Kitchen route | FL2VA · text only | Ref2VA · 9 images + 3 clips |
|---|---:|---:|
| Standard | 12,882 MiB · 51m 54s | 13,744 MiB · 57m 24s |
| GPU split | 6,130 MiB · 58m 34s | 6,480 MiB · 60m 18s |
| RAM offload | 4,325 MiB · 72m 15s | 4,515 MiB · 70m 02s |

With the default 2,048 MiB headroom on this machine, the planner selects standard for FL2VA and GPU split for Ref2VA. We varied headroom to exercise each route. The standard Ref2VA run used 1,024 MiB. Other applications can reduce free VRAM enough to stop a run at the live check.

[Stock comparison and matching criteria](docs/BENCHMARKS.md#kitchen-routes) · [Estimated and measured VRAM and RAM](docs/RESULTS.md#kitchen-estimates)

### Longer videos with RAM offload

Planner selected RAM offload for each run. The last two rows show the resized reference dimensions. [Kitchen](docs/RESULTS.md#kitchen-offload) · [Spark](docs/RESULTS.md#qhd-362f) · [Streaming references](docs/RESULTS.md#stream)

| Workload (362 frames at 24 fps, Spectrum OFF) | Attention | Output size | Dedicated VRAM | Peak Working Set | Total time |
|---|---|---|---:|---:|---:|
| **FL2VA** (text only) | Kitchen (overlap) | 2560×1440 | 9,796 MiB | 31,444 MiB | 7:00:33 |
| **FL2VA** (text only) | Spark | 2560×1440 | 11,503 MiB | 30,148 MiB | 2:13:18 |
| **Ref2VA** (9 images + 3 short 256×144 clips) | Spark | 2560×1440 | 11,735 MiB | 30,877 MiB | 2:34:39 |
| **Streaming Ref2VA** (9 images + **two 2560×1440 362f clips** → auto 992×544) | Spark | 1920×1088 | 11,554 MiB | 30,449 MiB | 4:42:03 |
| **Streaming Ref2VA** (9 images + **three 2560×1440 362f clips** → auto 800×448) | Spark | 1920×1088 | 13,378 MiB | 30,427 MiB | 4:50:53 |

Free VRAM across the GPU dropped to 1,112 MiB during the three-clip streaming test. Other GPU workloads can trigger a stop. We have not compared completed 362-frame Ref2VA videos against stock ComfyUI.

<details>
<summary>Kitchen and Spark estimates, long clips and transfer timings</summary>

### Kitchen estimates at smaller resolutions

For FL2VA at 864×480, Planner estimated **3,584 MiB** of peak dedicated VRAM and we measured **3,570 MiB**. Across seven cases covering two standard checkpoints and three derivatives, mean absolute error fell from **1,279 to 290 MiB**. All seven outputs matched stock ComfyUI bit for bit with the same checkpoint.

The more accurate estimate can change which route fits your budget. It does not reduce memory use on a given route. Figures exclude the safety margin and user headroom. [Measurements and scope](docs/RESULTS.md#kitchen-small)

### Kitchen RAM offload speed

The planner automatically overlaps transfers to RAM with the next computation on supported Kitchen offload paths.

| Text-only FL2VA, 20 steps | Sequential transfers | Overlapped transfers | Peak dedicated VRAM for both |
|---|---:|---:|---:|
| 1920×1088, 124 frames | 27m 44s | **23m 16s** | 3,956 MiB |
| 1536×864, 362 frames | 1h 10m 59s | **1h 03m 28s** | 4,421 MiB |
| 2560×1440, 362 frames | **6h 45m 57s** | 7h 00m 33s | 9,796 MiB |

The two transfer methods produced byte-identical MP4 files in all three cases. At the first two resolutions, every frame and audio sample also matched stock ComfyUI with Kitchen. At 2560×1440, we compared only the two RAM offload methods.

**Timing at 2560×1440** — Overlap took **3.6% longer** for the complete video. In a separate test on the same input, the current implementation took 2.83% less time on average for attention in the first three layers of step 1. Each layer produced identical output. We measured each full run once under different background GPU loads, so the cause of the slowdown remains uncertain. [Memory and timing](docs/RESULTS.md#kitchen-offload) · [Step timings and follow-up test](docs/RESULTS.md#kitchen-transfer-timing)

### Kitchen estimates for 15-second videos

On FL2VA’s standard Kitchen route, Planner estimates the first step and subsequent steps separately. All three tests used automatic route selection, 362 frames and 20 steps.

| Input | Estimated dedicated VRAM | Measured peak |
|---|---:|---:|
| 864×480, no images or audio guide | 5,248 MiB | 5,073.5 MiB |
| 1376×768, first and last images plus a 30-second audio guide | 11,520 MiB | 11,351.6 MiB |
| 1536×864, no images or audio guide | 13,504 MiB | 13,361.6 MiB |

All three runs matched stock ComfyUI bit for bit across all 20 steps, all 362 frames and the PCM audio. Estimates exclude the safety margin and user headroom. [When this applies](docs/GUIDE_EN.md#kitchen-stock) · [Measurements and errors](docs/RESULTS.md#kitchen-long)

**When VRAM is tight** — At 1536×864 and 362 frames, GPU splitting peaked at 6,298 MiB and RAM offload at 4,421 MiB. Both matched stock ComfyUI through the final output. Offload used about 1.9 GiB more physical RAM than GPU splitting and took longer.

**At 2560×1440 and 362 frames (about 15 seconds)**, Planner selected RAM offload automatically. Kitchen completed all 20 steps with text only and overlapped transfers. Dedicated VRAM peaked at **9,796 MiB** against an estimate of 9,824 MiB. Peak Working Set was 31,446 MiB with sequential transfers and 31,444 MiB with overlap.

With the same 13,815 MiB budget, Planner selected GPU splitting at 311 frames (13,130 MiB measured) and RAM offload at 328 frames (9,043 MiB measured). None of the three 2560×1440 frame counts had a full stock ComfyUI comparison. [Route selection and comparison scope](docs/RESULTS.md#kitchen-full)

**Memory before sampling** — The preparation estimate includes the temporary rise in Private Bytes during the final layer self-test (PreGate). At 362 frames, Planner estimated 13,248 MiB for preparation. Peaks were 13,139 MiB with sequential transfers and 13,136 MiB with overlap. [Memory measurements](docs/RESULTS.md#pregate-private)

### How Spark responds to resolution and duration

At **2560×1440 and 124 frames**, standard Spark used **10,991 MiB** against an estimate of **11,074 MiB**. At 362 frames, the same budget selects RAM offload. That route used **11,503 MiB** against an estimate of **11,535 MiB**. Both examples use text-only FL2VA, 20 steps and Spectrum off.

In six separate comparisons, every frame and the audio matched stock ComfyUI bit for bit. The longest test ran at 224×224 for 3,592 frames. [Resolution and VRAM budget examples](docs/RESULTS.md#spark-phases) · [Test conditions](docs/BENCHMARKS.md#spark-phases)

</details>

<details>
<summary>Output comparisons, derivative checkpoints and Ref2VA by resolution</summary>

### Output parity for standard and derivative models

**All eight pairs matched stock ComfyUI bit for bit with the same attention backend.** We compared model outputs and latents at all 20 steps, all 124 frames at 864×480, and audio PCM. Spark used the standard route. The table shows peak dedicated VRAM for the ComfyUI process in MiB (stock → kit).

| Tested checkpoint | Loader and input | Kitchen | Spark |
|---|---|---:|---:|
| PinkCherry v1.8 Hybrid | FL2VA · text only | 13,971 → 3,570 | 13,811 → 3,608 |
| DaSiWa V5XS | Ref2VA · 9 images + 3 clips | 14,072 → 3,738 | 13,784 → 3,608 |
| Standard FL2VA | FL2VA · text only | 13,803 → 3,570 | 13,745 → 3,608 |
| Standard Ref2VA | Ref2VA · 9 images + 3 clips | 14,032 → 3,862 | 13,963 → 3,798 |

The table uses a two-way split with RAM offload for Kitchen and standard attention for Spark. Automatic selection can choose a different route with a different memory footprint.

Peak physical RAM depends on the model. With Kitchen, PinkCherry went from 13.30 to 25.20 GiB and standard Ref2VA went from 40.36 to 25.70 GiB. [RAM usage and reproduction settings for all eight pairs](docs/BENCHMARKS.md#parity)

### Singularity × 10Eros Max PRISM INT8 (Ref2VA)

**All three Kitchen routes and all three Spark routes matched stock ComfyUI bit for bit when compared with the same attention backend.** We used nine reference images and three clips at 864×480, 124 frames and 20 steps with Spectrum off.

Each cell shows stock ComfyUI → Planner. We ran each configuration once.

| Planner route | Peak dedicated VRAM | Peak physical RAM | Elapsed time |
|---|---:|---:|---:|
| Kitchen · standard | 14,070 → 3,570 MiB (74.6% less) | 16.87 → 24.78 GiB | 4m 15s → 4m 37s |
| Kitchen · GPU split | 14,070 → 3,570 MiB (74.6% less) | 16.87 → 24.90 GiB | 4m 15s → 6m 56s |
| Kitchen · RAM offload | 14,070 → 3,570 MiB (74.6% less) | 16.87 → 25.24 GiB | 4m 15s → 8m 29s |
| Spark · standard | 14,264 → 3,738 MiB (73.8% less) | 16.95 → 25.02 GiB | 4m 02s → 4m 19s |
| Spark · GPU split | 14,264 → 3,878 MiB (72.8% less) | 16.95 → 25.03 GiB | 4m 02s → 6m 04s |
| Spark · RAM offload | 14,264 → 3,674 MiB (74.2% less) | 16.95 → 25.28 GiB | 4m 02s → 7m 29s |

On our test GPU, Planner automatically chose the **standard route** for both backends. It was the fastest Planner route for each. Kitchen RAM offload reduced peak dedicated VRAM during sampling from 3,398 to 2,023 MiB compared with the standard route. All three Kitchen routes peaked at 3,570 MiB after sampling.

At **1920×1088 and 362 frames**, Kitchen with GPU splitting completed with audio and used 9,495 MiB of peak dedicated VRAM. We did not run a stock comparison or test Spark at this resolution.

[Test conditions and parity checks](docs/BENCHMARKS.md#prism) · [Time and memory measurements](docs/RESULTS.md#prism)

### Ref2VA across resolutions (124 frames)

We used nine images and three clips for these separate 124-frame runs. All four pairs matched across all steps, frames and audio PCM with the same backend. [Test conditions](docs/BENCHMARKS.md#resolution)

| Output Resolution | Backend | Stock Dedicated VRAM | Kit Dedicated VRAM | Total Time (Stock → Kit) |
|---|---|---:|---:|---:|
| 864×480 | Spark | 13,963 MiB | **3,830 MiB** | 4m 23s → 4m 39s |
| 864×480 | Kitchen | 14,032 MiB | **3,894 MiB** | 4m 30s → 8m 30s |
| 1376×768 | Spark | 13,940 MiB | **4,853 MiB** | 7m 27s → 8m 00s |
| 1920×1088 | Spark | 14,019 MiB | **7,461 MiB** | 15m 15s → 14m 38s |

</details>

<details>
<summary>RAM use and the impact of images, audio and references</summary>

### How much system RAM does ComfyUI use?

**RAM概算（ComfyUI）** estimates the peak physical memory used by the ComfyUI process (Working Set). Expand**計算の内訳**for estimates during preparation, step 1 and later steps. The panel also shows Private Bytes, which measures private committed memory. The two metrics overlap. Do not add them. Leave room for your OS and other applications.

In four text-only tests at 864×480 after calibration, **mean absolute error was 33 MiB for Working Set and 174 MiB for Private Bytes**. All four outputs matched stock ComfyUI bit for bit with the same attention backend. Actual usage can exceed the estimate.

[Reading the estimates](docs/GUIDE_EN.md#ram-estimates) · [95 archived runs and four validation cases](docs/RESULTS.md#ram-phases)

### FL2VA with a first frame, a last frame, or both

Kitchen and Spark account for the memory used to process the images and for memory that can be reused between phases.

In four runs at 864×480, 124 frames and 20 steps, each output matched stock ComfyUI bit for bit on the same attention backend. Mean absolute errors for the peaks were **43.2 MiB for dedicated VRAM, 20.2 MiB for Working Set and 34.9 MiB for Private Bytes**. Two configurations also contributed to calibration. Separate measurements up to 2560×1440 ended after step 1.

[When these estimates apply](docs/GUIDE_EN.md#fl2va-memory) · [Results and higher-resolution measurements](docs/RESULTS.md#fl2va-frames)

### FL2VA with an audio guide

ComfyUI encodes the entire audio clip even when only a few seconds fit in the video. After you queue a job, the planner estimates the encoder peak separately from the memory needed to sample with the portion that fits.

All four tests with 3–30 seconds of audio at 864×480, 124 frames and 20 steps matched stock ComfyUI bit for bit on the same backend. Mean absolute peak errors were **67.2 MiB for dedicated VRAM, 24.4 MiB for physical RAM and 42.1 MiB for Private Bytes**. These runs repeated the input conditions used for calibration.

[Duration limits and start frame](docs/GUIDE_EN.md#audio-guide-memory) · [Four comparisons and two higher-resolution measurements](docs/RESULTS.md#audio-guide)

### Ref2VA with images and videos

Check the estimate **after queuing** to include the reference media. For long clips, use the [streaming workflow](example_workflows/h3_ref2va_stream_auto_ui.json). It reads one video at a time. Sampled frames and Qwen processing still consume memory as the number or resolution of references grows.

All four comparisons at 864×480, 124 frames and 20 steps matched stock ComfyUI bit for bit on the same attention backend. Inputs were one image, one video, or nine images plus three videos. **Mean absolute error for peak Working Set fell from 88.8 to 25.2 MiB**. For step 1 dedicated VRAM it fell from 414.8 to 182.3 MiB. The overall VRAM estimates stayed the same in all four cases.

[How inputs affect memory](docs/GUIDE_EN.md#ref2va-memory) · [Four comparisons and 45 archived runs](docs/RESULTS.md#ref2va-inputs)

</details>

## Troubleshooting

- **Qwen VBAR W2 or cuBLASLt error** — [Check DynamicVRAM and PyTorch](docs/GUIDE_EN.md#runtime-check).
- **Red or missing nodes** — Check the three kit folders and two external nodes. Find the first import error in the startup log. If a model is missing, select the installed file under `モデル選択`.
- **The queue says complete but there is no video** — Open `判定レポート` for the reason. Close GPU applications if free VRAM is low. Reduce resolution or frame count if the estimate exceeds the budget.
- **Stopped after loading reference clips** — If the message suggests a value such as `video_width_limit=608`, enter it in the reference pack’s advanced settings and queue again if you accept smaller references. The planner never retries automatically.
- **Ref2VA stays yellow after queuing** — The estimate can be provisional even when it includes the references and fits the budget. Check `判定レポート` for any stop reason.

[Troubleshooting guide](docs/GUIDE_EN.md#troubleshooting)

## Documentation

| Topic | Document |
|---|---|
| Complete setup, model paths, Ref2VA & streaming controls, Planner UI dictionary, and troubleshooting | [**English User Guide (`docs/GUIDE_EN.md`)**](docs/GUIDE_EN.md) |
| Japanese full user guide | [**Japanese User Guide (`docs/GUIDE_JA.md`)**](docs/GUIDE_JA.md) |
| Spark phase estimates, measured peaks and route selection | [6 measured runs](docs/spark-phases.csv) · [30 simulated budgets and inputs](docs/spark-budgets.csv) |
| Kitchen route comparisons, memory by resolution and reference input, estimate accuracy | [Full results](docs/RESULTS.md) · [7 Kitchen estimates](docs/kitchen-small.csv) · [16 Kitchen measurements](docs/kitchen-routes.csv) · [9 PRISM runs](docs/prism.csv) · [46 resolution and reference measurements](docs/benchmarks.csv) |
| Derivative and standard checkpoint comparisons, output equivalence scope, and methodology | [**Stock Comparison (`docs/BENCHMARKS.md`)**](docs/BENCHMARKS.md) |
| Issue reporting checklist, offline validation (`tools/check_release.py`), and CUDA DLL rebuild | [**Contributing (`CONTRIBUTING.md`)**](CONTRIBUTING.md) |
| Licenses (`GPL-3.0-or-later`, `Apache-2.0` CUDA sources, NVIDIA CUDA Runtime, attributions) | [**Notices (`NOTICE.md`)**](NOTICE.md) · [**GPL Text (`LICENSE`)**](LICENSE) |
