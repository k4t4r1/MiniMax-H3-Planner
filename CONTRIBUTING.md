# 開発・検証・不具合報告ガイド / Contributing

[日本語README](README.md) · [English README](README_EN.md) · [ユーザーガイド](docs/GUIDE_JA.md) · [English Guide](docs/GUIDE_EN.md) · [ライセンスと出典](NOTICE.md)

[日本語](#ja) · [English](#en)

---

<a id="ja"></a>
## 1. 不具合報告（Issueテンプレート）

不具合や想定外の停止を報告する際は、**個人名を含むファイルパス、非公開プロンプト、メタデータ、入力画像・動画、モデルの重みファイルは添付せず伏せたうえで**、以下の項目を添えてください。

```text
【動作環境】
- OS / GPU / VRAM容量: （例: Windows 11 x64 / RTX 4070 Ti SUPER 16 GB）
- システムRAM / 空き容量 / ドライバー版:
- ComfyUI / PyTorchバージョン:
- comfy-kitchen / comfy-aimdoバージョン:
- H3-OptimizationsのコミットID（ZIP導入時は配布元のURL）とComfyUI-Spectrum-MiniMax-H3のバージョン

【実行条件】
- 開いたワークフロー名 / モデル種別（FL2VA or Ref2VA）:
- 解像度 / フレーム数 / ステップ数:
- 計算方式（Spark or Kitchen） / Spectrum（ON or OFF）:
- 参照素材の有無・種類・本数（画像○枚、動画○本、音声ガイド秒数、追加LoRA）:

【再現手順と症状】
1. どの作例を開き、どの項目を変更したか:
2. 何を期待し、どの段階で止まったか:
3. 最初の例外ログ、または「判定レポート（PLAN_REPORT）」の全文:
（※出力差の報告ではseedを固定し、最初に差が出た箇所を記載してください）
```

---

## 2. リポジトリ構成とオフライン検証

| パス | 役割 |
|---|---|
| [`custom_nodes/H3-Sampling-Planner/`](custom_nodes/H3-Sampling-Planner/) | Planner UI、VRAM/RAM予算計算、経路選択、環境チェック、Ref2VA参照処理、逐次デコード保存 |
| [`custom_nodes/H3ModelLoaders/`](custom_nodes/H3ModelLoaders/) | 役割検証付きモデルローダー 5 種、10 スロット追加LoRAスタック |
| [`custom_nodes/ComfyUI-H3-Adaptive-VRAM/`](custom_nodes/ComfyUI-H3-Adaptive-VRAM/) | Qwen用VBARメモリ窓（W2）および工程別の厳密メモリ解放ノード |
| [`example_workflows/`](example_workflows/) | ComfyUI用サンプルワークフロー 7 本（サブグラフ定義を含む） |
| [`cuda/`](cuda/) | Sparkヘッド分割ネイティブ実装のCUDAソース、ビルドスクリプト、ライセンス表記 |
| [`tools/check_release.py`](tools/check_release.py) | GPU・ComfyUI不要のオフライン整合性チェックスクリプト（Python 3.10+ 標準ライブラリのみ） |

### リリース前オフラインチェックの実行

リポジトリのルートディレクトリでPython 3.10以上を使って実行します（GPUやComfyUI環境は不要です）。

```bash
python -B tools/check_release.py
python -B -m unittest discover -s tools
```

`unittest`では、Kitchenの経路選択、作業領域の計算、参照素材のRAM加算も確認します。Node.jsがある環境では、ブラウザ側とPython側の概算も比較します。

`check_release.py`は推論を実行せずに以下を一括検査します。
- 3 パッケージの構成・`LICENSE`一致・`pyproject.toml`・全`.py`構文・全`.py`/`.js`のSPDXヘッダ
- `vram_calibration.json`の構文と、同梱`spark_tiles_multi.dll`のSHA-256（`spark_hg4.py`の`DIGEST`との一致）
- `cuda/`ソース・ヘッダ・ライセンスファイルの存在確認
- step 1直前停止時の再試行アドバイス計算ロジックの単体テスト
- ワークフローJSON 7本のノード接続整合性・初期値・ローカル個人パス混入なしの確認
- 全Markdownドキュメント内の相対リンク・画像リンク切れ検査

### 実装変更時の検証ルール

- 実装を変更した場合は、3 フォルダを揃えた隔離環境で作例を開き、入力欄・配線・画面表示・予算判定を確認してください。
- メモリ予測式を変更する場合は、Python側（`vram_plan.py`）とブラウザ側（`web/vram_plan_core.js`）の両方で同一入力の結果を確認してください。
- 「出力が維持される」ことを主張する場合は、**通常 20 step・Spectrum OFF・同一seed・同一入力**で各方式の標準経路と比較してください（比較基準は[BENCHMARKS.md](docs/BENCHMARKS.md)を参照）。実機計測を行っていない環境を「対応確認済み」とは記載しません。

---

<a id="cuda"></a>
## 3. ネイティブSpark分割ライブラリ（`spark_tiles_multi.dll`）のビルド

Windows用バイナリは`custom_nodes/H3-Sampling-Planner/runtime/spark_tiles_multi.dll`に配置されており、実行時に[`spark_hg4.py`](custom_nodes/H3-Sampling-Planner/runtime/spark_hg4.py)内の`DIGEST`（SHA-256）と照合してからロードされます（出荷バイナリの整合性確認であり、ComfyUI本体のバージョン制限リストではありません）。

ローカルで再ビルドする場合は、[`cuda/build.cmd`](cuda/build.cmd)内の全ターゲットアーキテクチャ（SM80, 86, 89, 90, 100, 120, 121）をサポートするCUDA Toolkitと、**x64 Native Tools Command Prompt for Visual Studio**を使用します。

```bat
cd cuda
build.cmd
certutil -hashfile spark_tiles_multi.dll SHA256
```

- `build.cmd`は`cuda/`直下にDLLを出力します（インストール済みノードは直接上書きしません）。実機ハードウェアで検証済みなのは**SM89**のみです。
- コンパイラ版やフラグによりバイナリや数値結果が変わる可能性があり、バイト単位の完全再現ビルドは確立していません。新しいDLLを試す際は、隔離環境で`DIGEST`とDLLを同時に差し替え、必ず標準Sparkに対する分割経路の一致試験を実行してください（比較チェックを無効化しないでください）。
- 再配布時は完全なCUDAソース、ビルド手順、および [第三者ライセンス表記（`NOTICE.md` / `cuda/NOTICE`）](NOTICE.md) を保持してください。

### 公開前チェックリスト

- 3 つのカスタムノードパッケージのバージョン番号が揃っていること。ソースアーカイブと配布ZIPの新規展開後の両方で`tools/check_release.py`が通ること。
- モデル重み、非公開テスト素材、プロンプト、実行キャッシュ、ローカルログ、生成動画をコミット・同梱しないこと。
- 改善点だけでなく、計測された速度低下や制約も正直に記載すること。
- すべてのコントリビューションは対象コンポーネントのライセンス（ノード本体は`GPL-3.0-or-later`、CUDA部分は`Apache-2.0`）と互換性を保ち、派生元の帰属表示を維持すること。

---

<a id="en"></a>
## English Guide for Contributors

### Reporting an Issue

Please include your OS, GPU model and VRAM, total/available system RAM, NVIDIA driver version, ComfyUI, PyTorch, `comfy-kitchen`, `comfy-aimdo`, and `ComfyUI-Spectrum-MiniMax-H3` versions. Include the `H3-Optimizations` commit ID or ZIP URL. State the workflow filename, model variant (`FL2VA` or `Ref2VA`), resolution, frame count, backend (`Spark` or `Kitchen`), Spectrum setting, steps, and the count/type of references. Attach the first traceback or the full `PLAN_REPORT` stop message. **Redact private file paths, prompts, metadata, and media, and never attach model weights.**

### Offline Verification & Code Changes

Run `python -B -m unittest discover -s tools` for route selection, workspace sizing, and reference RAM tests. Install Node.js to include the JavaScript and Python estimator cross-check.

Run `python -B tools/check_release.py` from the repository root (Python 3.10+, standard library only, no GPU required) to verify package layout, syntax, SPDX headers, `LICENSE` parity, calibration JSON, DLL SHA-256 digest, workflow graph links/defaults, step-1 retry conditions, and all local Markdown links.

When changing memory formulas, verify both Python (`vram_plan.py`) and browser JS (`web/vram_plan_core.js`) against identical inputs. Any claim of output equivalence must be verified at 20 ordinary steps, Spectrum OFF, fixed seed, and identical inputs against the matching stock backend ([see methodology](docs/BENCHMARKS.md)). Never mark untested hardware or OS platforms as validated.

### Rebuilding `spark_tiles_multi.dll`

See the `build.cmd` commands in [Section 3](#cuda) above. Use an x64 Visual Studio developer command prompt with a CUDA Toolkit supporting SM80, 86, 89, 90, 100, 120, and 121 (only SM89 has been hardware-tested). `spark_hg4.py` verifies the DLL's SHA-256 against `DIGEST` before loading; test any newly built DLL and updated `DIGEST` together in an isolated checkout against standard Spark without disabling output comparisons, and retain all sources and [third-party notices](NOTICE.md) in any redistribution.
