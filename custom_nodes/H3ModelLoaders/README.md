# H3 Model Loaders (`H3ModelLoaders`)

導入後は、展開したキットの`README.md`と`docs/GUIDE_JA.md`を参照してください。作例は展開先の`example_workflows/`にあります。

After installation, open `README_EN.md` and `docs/GUIDE_EN.md` in the extracted kit. The examples are in its `example_workflows/` folder.

MiniMax H3 Plannerキットを構成する 3 パッケージの 1 つで、役割別のモデルローダーと検証付き 10 スロット追加LoRAスタックを提供します（ライセンス: [GPL-3.0-or-later](LICENSE)）。`ComfyUI/custom_nodes/`直下に他の 2 パッケージ（`H3-Sampling-Planner`、`ComfyUI-H3-Adaptive-VRAM`）と一緒に配置して使用します。

## 収録ノード / Included Nodes

- **H3 Model (FL2VA)** (`H3RuntimeModelLoader`): テキスト／先頭・末尾画像生成用のFL2VAモデルを読み込みます。
- **H3 Model (Ref2VA)** (`H3RuntimeReferenceModelLoader`): 画像・動画参照生成用のRef2VAモデルを読み込みます。

- **H3 Text Encoder** (`H3RuntimeTextEncoderLoader`): MiniMax H3用のQwen3-VLテキスト／画像エンコーダー（`type="minimax"`）を読み込みます。
- **H3 Video VAE** (`H3RuntimeVideoVAELoader`) / **H3 Audio VAE** (`H3RuntimeAudioVAELoader`): ヘッダおよび潜在次元を検査し、映像用VAEと音声用VAEの誤選択を防止して読み込みます。
- **H3 Additional LoRA Stack (10 slots)** (`H3AdditionalLoRAStack`): 最大 10 個の追加モデルLoRAをスロット順（`01`〜`10`、強度 `-4.0`〜`4.0`）に形状検査付きで適用します（空スロット・強度 `0` はスキップ）。蒸留LoRAも選べます。適合するモデルを確認し、強度・ステップ数・サンプラーは個別に設定してください。

FL2VA・Ref2VAの候補は重みの構造と量子化設定で絞ります。種別を判別できない対応ファイルは両方で手動選択できます。

モデルの配置先と各ファイルの入手先は、展開したキットのユーザーガイド「2. モデルの用意とComfyUI起動オプション」にあります。
