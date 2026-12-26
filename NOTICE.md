# MiniMax H3 Planner 1.0.0 — License & Third-Party Notices

Copyright (C) 2026 katari and contributors

[日本語README](README.md) · [English README](README_EN.md) · [GPL-3.0本文](LICENSE) · [CUDA Apache-2.0](cuda/LICENSE) · [CUDA Upstream NOTICE](cuda/NOTICE)

---

## コンポーネント別ライセンス一覧 / Component License Summary

| コンポーネント / パス | ライセンス / 条件 | 同梱有無 |
|---|---|---|
| **本キットの独自部分**（`custom_nodes/`内 3 パッケージ、`example_workflows/`、`docs/`、`tools/`） | [**GPL-3.0-or-later**](LICENSE) | 同梱（各ノードフォルダにも`LICENSE`を収録） |
| **ComfyUI由来コードの改変箇所**（`embedding_chunked.py`内`_chunked_embed_and_pack`） | [**GPL-3.0-or-later**](LICENSE)（Comfy-Org/ComfyUI由来） | 同梱 |
| **Spark分割用CUDAソース**（`cuda/*.cu`, `cuda/*.cuh` — ComfyKitchen 0.2.43由来改変） | [**Apache-2.0**](cuda/LICENSE)（SageAttention / FlashInfer等の原表記を含む） | 同梱（[`cuda/NOTICE`](cuda/NOTICE)参照） |
| **ビルド済みWindows DLL**（`runtime/spark_tiles_multi.dll`） | 上記Apache-2.0 CUDAソース ＋ **NVIDIA CUDA Runtime静的リンク**（[CUDA Toolkit EULA](https://docs.nvidia.com/cuda/eula/index.html)適用） | 同梱 |
| **外部カスタムノード**（`ComfyUI-Spectrum-MiniMax-H3`, `H3-Optimizations`） | 各配布元のライセンス（SpectrumはGPL-3.0-or-later） | **非同梱**（利用者が別途導入） |
| **モデル重み・参照素材・外部LoRA**（`Comfy-Org/MiniMax-H3`等） | 各モデル配布元の利用規約 | **非同梱**（利用者が別途取得） |

---

## 1. License scope / 適用範囲

The original work by katari and contributors in this kit, including the three custom node packages, example workflows, documentation and support scripts, is offered under the [GNU General Public License, version 3 or later](LICENSE). Third-party code, assets and runtime components retain their own terms. The CUDA sources have a separate [Apache-2.0 license](cuda/LICENSE). Preserve the notices below and the notices in each source file.

自作部分は[GPL-3.0-or-later](LICENSE)です。各ノードのフォルダにも同じライセンス本文を収録しています。第三者のコード、UI・ライブラリ、外部モデルにはそれぞれの利用条件が適用されます。下記のライセンス表示と各ソースファイル内の原表記を保持してください。

---

## 2. ComfyUI（由来コードと主な改変履歴）

- [Comfy-Org/ComfyUI](https://github.com/Comfy-Org/ComfyUI)のGPL-3.0コードに由来する箇所があります。
- `custom_nodes/H3-Sampling-Planner/runtime/embedding_chunked.py`の`_chunked_embed_and_pack`は、ComfyUI 0.42.1の`comfy/ldm/minimax/model.py`にある`MiniMaxH3Model._embed_and_pack`（元メソッドのSHA-256: `91a2d425d08d8a25f7de7acb67c030a3593d22ff186abf307af3f2dfc011a022`）を **2026-11-18** に改変したものです。映像と音声の射影を行単位のまとまりで計算し、計算用dtypeへ変換して出力の該当位置に直接書き込みます。
- **主な機能統合履歴:**
  - **2026-12-14:** 通常サンプリング用に実行処理を統合
  - **2026-12-17:** Ref2VAの参照入力・メモリ解放・時間方向の映像復号を追加
  - **2026-12-20:** ローカル動画の逐次読み込み、参照幅の自動選択とstep 1直前停止時の再試行候補を追加
  - **2026-12-23**　Kitchenで標準・GPU内分割・RAM退避の自動選択を追加し、VRAMとRAMの概算を更新
- ComfyUI本体の実行環境とモデルの重みは別途導入してください。ドキュメント内の画面例はComfyUI上のPlannerを撮影したものです。

---

## 3. Comfy Kitchen and native runtime（CUDAソースと同梱DLL）

Copyright (c) 2025 Comfy Org. All rights reserved.

This product includes software developed at NVIDIA CORPORATION.

The Spark library at `custom_nodes/H3-Sampling-Planner/runtime/spark_tiles_multi.dll` was built from the accompanying CUDA sources with the static NVIDIA CUDA Runtime. See the [upstream notices](cuda/NOTICE), the [CUDA Toolkit license and supplement](https://docs.nvidia.com/cuda/eula/index.html) and [build notes](CONTRIBUTING.md#cuda). The GPL grant for the nodes does not relicense NVIDIA components. Additional credits in `math.cuh` and `mma.cuh` include the SageAttention and FlashInfer teams. See [Comfy Kitchen](https://github.com/Comfy-Org/comfy-kitchen) for upstream development.

`cuda/`のCUDAコードはComfyKitchen 0.2.43を基に、**2026-12-13** までにSparkのヘッド分割、並べ替え、および作業領域を変更したものです。[Apache License 2.0](cuda/LICENSE)と [原文のNOTICE](cuda/NOTICE)を同梱しています。各ソースファイル内の表示とNVIDIA CUDA Runtime等に関する記載を参照してください。`runtime/spark_tiles_multi.dll`は当該CUDAソースに対応します。付属の[`cuda/build.cmd`](cuda/build.cmd)はVisual Studioのx64開発者環境と対応するCUDA Toolkitを必要とします（再ビルドしたDLLのバイト一致は未確認です）。Plannerは分割実行の前にビルド済みDLLのSHA-256ハッシュを確認します。

---

## 4. External Custom Node Dependencies（外部依存ノード）

### Spectrum

Copyright (C) 2026 xmarre

[ComfyUI-Spectrum-MiniMax-H3](https://github.com/xmarre/ComfyUI-Spectrum-MiniMax-H3/tree/7df883bb2361b7884ad789e97effd1dc37c8963a)はGPL-3.0-or-laterの外部依存パッケージです。配布元の本体および差分パッチは同梱していません。2026-12-14 版以降、Plannerの`spectrum_bridge.py`が実行中のモデルに対して最終層と予測時の空きVRAMを確認します。

### H3-Optimizations

[H3-Optimizations by Zironic](https://github.com/Zironic/H3-Optimizations)は外部依存パッケージです。実行時に対応APIを確認して使用します。パッケージ本体やモデルの重みは同梱していません。 動作確認には[H3-Optimizations（mainの検証時点`cbb2ff0`）](https://github.com/Zironic/H3-Optimizations/tree/cbb2ff0b42c35b787de309932528333d1dd86f43)を使用しました。[指定理由と導入方法](docs/GUIDE_JA.md#h3-optimizations)をご確認ください。

---

## 5. Models（モデル重み・素材）

Model files, reference media and external LoRAs are not included. Consult [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) and the original publishers for model terms. MiniMax H3 Planner is a community project.

---

## Header artwork / ヘッダー画像

Typography outlines (`<path>`) in `docs/images/h3-planner-*.svg` use **Inter** (`Inter-Bold.otf`, `Inter-Regular.otf`, Version `3.019`),
Copyright © 2020 The Inter Project Authors (Rasmus Andersson, https://github.com/rsms/inter),
licensed under the **SIL Open Font License, Version 1.1** (`OFL-1.1`). No font files are bundled.
