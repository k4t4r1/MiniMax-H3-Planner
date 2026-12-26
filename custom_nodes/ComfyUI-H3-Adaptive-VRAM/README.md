# H3 Adaptive VRAM (`ComfyUI-H3-Adaptive-VRAM`)

導入後は、展開したキットの`README.md`と`docs/GUIDE_JA.md`を参照してください。作例は展開先の`example_workflows/`にあります。

After installation, open `README_EN.md` and `docs/GUIDE_EN.md` in the extracted kit. The examples are in its `example_workflows/` folder.

MiniMax H3 Plannerキットを構成する 3 パッケージの 1 つで、ComfyUIのDynamicVRAM / `comfy-aimdo`環境下でQwenエンコーダーのメモリ窓制御と工程別の厳密なメモリ解放を行うノード群です（ライセンス: [GPL-3.0-or-later](LICENSE)）。`ComfyUI/custom_nodes/`直下に`H3-Sampling-Planner`・`H3ModelLoaders`と揃えて配置します（`comfy-aimdo`ホイール自体は同梱せず、ComfyUIのPython環境に導入済みのものを使用します）。

## 収録ノード / Included Nodes

- **H3 Qwen VBAR Window W2 (Experimental)** (`H3QwenVBARRangeW2`): Qwenの重みを処理する単位は通常 2 層（W2）です。Ref2VAの参照用ウィンドウでは 1 層ずつ（W1）処理します。どちらも同じノードを使います（ComfyUI環境の`comfy-aimdo`やウィンドウ状態が安全検査を満たさない場合は停止します）。
- **H3 Qwen VBAR Watermark Limit (Experimental)** (`H3QwenVBARWatermarkLimit`): Qwen条件付けの前に、モデル単位で検査済みのVBARウォーターマーク上限を設定します。
- **H3 Qwen Phase VBAR Release** (`H3QwenPhaseVBARRelease`): 条件付け完了後、接続されたQwenテキストエンコーダーの常駐ページのみを解放します。
- **H3 Model After Phase Release** (`H3ModelAfterPhaseRelease`): 解放トークンの完了を待ってから後続のH3生成モデルを遅延解決するバリアノードです。
- **H3 Strict Conditioning Phase Release (Experimental)** / **H3 Strict Denoise Phase Release (Experimental)** / **H3 Strict Audio VAE Phase Release (Experimental)**: 各工程の完了後に、明示的に接続された対象ModelPatcherのみを検証して解放し、無関係なロード済みモデルには影響を与えません。

全作例でQwenのメモリ管理を使います。ComfyUIの起動ログで`DynamicVRAM support detected and enabled`を確認してください。
