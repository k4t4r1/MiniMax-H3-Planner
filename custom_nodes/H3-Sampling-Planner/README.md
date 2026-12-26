# H3 Sampling Planner (`H3-Sampling-Planner`)

導入後は、展開したキットの`README.md`と`docs/GUIDE_JA.md`を参照してください。作例は展開先の`example_workflows/`にあります。

After installation, open `README_EN.md` and `docs/GUIDE_EN.md` in the extracted kit. The examples are in its `example_workflows/` folder.

このフォルダはMiniMax H3 Plannerのメインパッケージです（[GPL-3.0-or-later](LICENSE)）。同梱の`H3ModelLoaders`と`ComfyUI-H3-Adaptive-VRAM`、外部の`H3-Optimizations`と`ComfyUI-Spectrum-MiniMax-H3`をそれぞれ`ComfyUI/custom_nodes/`直下に配置します。

## 主な収録ノード / Included Nodes

- **H3 Sampling Planner** (`H3SamplingPlanner`) は必要なVRAMとRAMを概算し、実行直前に空きVRAMを確認します。KitchenとSparkのどちらでも、指定した方式の中で標準 → GPU内分割 → RAM退避の順に、予算と実行条件を満たす最初の経路を選びます。
- **Apply Planned H3 Backend** (`H3SamplingBackendApply`) は選ばれた経路をモデルに適用します。サンプリングの途中で経路は切り替わりません。
- **H3 Plan Report View** (`H3PlanReportView`): キュー実行時の詳細なメモリ計算内訳、警告、停止理由（`PLAN_REPORT`）を表示します。
- **H3 Reference Pack · Stream Video** (`H3StreamReferencePack`) / **H3 Reference Pack** (`H3ReferencePack`) / **H3 Reference to Video** (`H3ReferenceToVideo`): Ref2VA用の画像（最大 9 枚）・動画（最大 3 本）参照入力および逐次読み込み・参照幅自動選択を扱います。
- **H3 Frame Input（任意）** (`H3FrameInput`) / **H3 Audio Guide Input（任意）** (`H3AudioGuideInput`) / **H3 Audio Guide（任意）** (`H3AudioGuide`): 先頭・末尾・参照画像と音声ガイド（目安 15 秒・上限 30 秒）の入力ノードです。
- **H3 Stream Decode Save** (`H3StreamDecodeSave`): 時間方向の分割復号と音声付きMP4保存・一時ホストバッファ解放を行います。
- **H3 Final Layer PreGate** / **H3 Text Vision Boundary** / **H3 Planner Sampler**: 付属ワークフロー内部で最終層ピン留め検証・画像処理後のメモリ解放・サンプラー選択を担う補助ノードです。

検証したH3-Optimizationsのコミットは`cbb2ff0b42c35b787de309932528333d1dd86f43`、Spectrumは `0.2.30` です。導入後にDynamicVRAMの起動ログを確認してください。
