<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/h3-planner-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/images/h3-planner-light.svg">
    <img alt="MiniMax H3 Planner — ComfyUIで音声付き動画の生成とメモリ管理を行うカスタムノード集" src="docs/images/h3-planner-light.svg" width="640">
  </picture>
</p>

# MiniMax H3 Planner v1.0.0

**ComfyUIでMiniMax H3の音声付き動画を生成するためのカスタムノード集です。** 解像度と長さを選ぶと、生成前に必要なVRAMとシステムRAMの目安が分かります。GPUのメモリに収まらないときは、設定をどこまで下げればよいかを確認できます。

[English](README_EN.md) · [ユーザーガイド（詳細・設定・トラブル対処）](docs/GUIDE_JA.md) · [実測データ総覧](docs/RESULTS.md) · [標準経路との比較](docs/BENCHMARKS.md) · [開発・不具合報告](CONTRIBUTING.md) · [ライセンス](NOTICE.md)

## Plannerでできること

- **VRAMが足りないときに設定を見直す**　条件に合う候補があれば、解像度を保って動画を短くする案と、長さを保って解像度を下げる案を表示します。キュー投入後に実際の参照素材や音声ガイドを含めて再計算し、重い処理の直前にも空きVRAMを確認します。
- **予算に合わせてメモリの使い方を選ぶ**　計算方式はKitchenとSparkから自分で選びます。Plannerは指定した方式の中で、標準 → GPU内分割 → RAM退避の順に調べ、VRAM予算と実行条件を満たす最初の経路を選びます。
- **長い動画を参照する**　Ref2VAでは、参照動画を 1 本ずつ読み込めます。出力サイズと長さを保ったまま、予算に合わせて参照動画の幅を 32 px刻みで調整できます。参照素材を縮小すると生成結果も変わる場合があります。

<p align="center">
  <img src="docs/images/planner-spark-ram.png" width="660" alt="SparkでRAM退避を自動選択したPlanner。VRAM予算 13.49 GiBに対して必要量は 11.25 GiB、残りは 2.24 GiB。">
  <br>
  <sub>2560×1440・約 15 秒の動画で、PlannerがSparkのRAM退避を自動選択した例です。生成前の概算値は、メモリ管理方式や起動オプションによって変わります。</sub>
</p>

## 導入前に確認すること

**Windows x64とNVIDIA GPUが対象です。** ComfyUI本体や外部ノードのソースはそのまま使えます。

**同梱の作例にはDynamicVRAMとWindows CUDA 13版のPyTorchが必要です。** 起動時の確認方法は[環境の確認](docs/GUIDE_JA.md#runtime-check)を参照してください。

| 項目 | 目安 |
|---|---|
| [動作を確認した環境](docs/GUIDE_JA.md#setup) | ComfyUI 0.49.0、Python 3.13.14、PyTorch 2.14.1+cu130、Comfy Kitchen 0.2.44、RTX 4070 Ti SUPER（16 GB） |
| VRAM | **16 GBは検証機の容量です。** 必要量は解像度、長さ、参照素材、実行経路で変わります。ほかのGPUやドライバーでの動作や出力一致は未確認です。 |
| システムRAM | 32 GB以上を推奨します。高解像度や動画参照、RAM退避を使う場合は、64 GB程度と十分なページファイルを推奨します。[本キットの実測 42 件](docs/RESULTS.md#memory)ではComfyUIプロセスの物理RAM使用量（Working Set）のピークが 24.9〜33.4 GiBでした。 |

**モデルの合計容量**　FL2VAまたはRef2VAのどちらか一方で約 40.1 GB、両方で約 61.0 GBです。ComfyUI、Python環境、生成物の空き容量は別に用意してください。

## 最初の動画を生成する

### 1. 外部ノードを 2 つ導入する

ComfyUIを終了してから、次の 2 つを`ComfyUI/custom_nodes/`に導入します。**同梱の 7 作例はSpectrumをOFFにしても両方必要です。** 外部ノードとモデルはこのZIPに含まれません。

- [H3-Optimizations（mainの検証時点`cbb2ff0`）](https://github.com/Zironic/H3-Optimizations/tree/cbb2ff0b42c35b787de309932528333d1dd86f43) · [検証版ZIPをダウンロード](https://github.com/Zironic/H3-Optimizations/archive/cbb2ff0b42c35b787de309932528333d1dd86f43.zip)
- [ComfyUI-Spectrum-MiniMax-H3](https://github.com/xmarre/ComfyUI-Spectrum-MiniMax-H3/tree/7df883bb2361b7884ad789e97effd1dc37c8963a)（検証版 0.2.30、`7df883b`） · [検証版ZIPをダウンロード](https://github.com/xmarre/ComfyUI-Spectrum-MiniMax-H3/archive/7df883bb2361b7884ad789e97effd1dc37c8963a.zip) · [版の確認とエラー対処](docs/GUIDE_JA.md#spectrum-install)

H3-Optimizationsは上記のZIPを使ってください。同じバージョン番号でも、[次の変更`f195ca4`](https://github.com/Zironic/H3-Optimizations/commit/f195ca494c876007ad7fa04561c30af49ed2b0c2)で一部のINT8処理が変わりました。`Lower VRAM (slower)` でVの量子化スケールをチャンクごとに計算すると丸め結果が変わり、標準経路と一致しない場合があります。[確認と導入の手順](docs/GUIDE_JA.md#h3-optimizations)

### 2. 本キットの 3 フォルダをコピーする

ZIPを展開し、[`custom_nodes/`](custom_nodes/)の中の 3 フォルダをそれぞれ`ComfyUI/custom_nodes/`の直下に置きます。各フォルダを開いてすぐに`__init__.py`が見えることを確認してください。同名のフォルダがすでにある場合は、先に`custom_nodes/`の外へ移してください。

作例とガイドは展開先の`example_workflows/`と`docs/`にあります。コピー後もキットの展開先を残しておくと、すぐに参照できます。

```text
ComfyUI/
├─ custom_nodes/
│  ├─ H3-Sampling-Planner/          ← 本キット (1/3) プランナー・実行・保存
│  ├─ H3ModelLoaders/               ← 本キット (2/3) モデル選択・追加LoRA
│  ├─ ComfyUI-H3-Adaptive-VRAM/     ← 本キット (3/3) Qwenメモリ管理・工程別解放
│  ├─ H3-Optimizations/             ← Step 1で別途導入
│  └─ ComfyUI-Spectrum-MiniMax-H3/  ← Step 1で別途導入
└─ models/
```

### 3. 生成モデルと共通モデルを配置する

[Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3)から、使いたい生成モデル 1 つと共通の 3 ファイルを用意します。両方の生成モデルを使う場合は計 5 ファイルです。下表のファイル名から各モデルの配布ページを開けます。

| 区分 | 用途 | 配置先（`ComfyUI/models/`からの相対パス） | ファイル名 |
|---|---|---|---|
| **生成モデル（片方または両方）** | テキスト／先頭・末尾画像から生成（**FL2VA**） | `diffusion_models/MiniMax-H3/` | [`minimax_h3_fl2va_pruned_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors) |
| **生成モデル（片方または両方）** | 画像・動画素材を参照して生成（**Ref2VA**） | `diffusion_models/MiniMax-H3/` | [`minimax_h3_ref2va_pruned_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors) |
| **共通（必須）** | テキスト・画像エンコーダー（Qwen） | `text_encoders/MiniMax-H3/` | [`qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors) |
| **共通（必須）** | 映像VAE | `vae/MiniMax-H3/` | [`minimax_h3_video_vae_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/vae/minimax_h3_video_vae_int8_convrot.safetensors) |
| **共通（必須）** | 音声VAE | `vae/MiniMax-H3/` | [`minimax_h3_audio_vae_fp32.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/vae/minimax_h3_audio_vae_fp32.safetensors) |

<details>
<summary>派生モデルの選び方と対応条件</summary>

動画モデルの`.safetensors`を`ComfyUI/models/diffusion_models/`に置きます。名前の変更は不要です。動画ローダーはファイルの中身を調べ、H3の対象 200 層すべてが**ConvRot INT8（グループサイズ 256）** のモデルを候補にします。

- 系統を判別できないファイルは両方の一覧に表示します。配布元が指定する系統で手動選択してください。FL2VAの `(Auto)` は系統不明のファイルを選びません。Ref2VAは常に手動選択です。
- **PinkCherry v1.8 Hybrid**はFL2VA、**DaSiWa V5XS**と**Singularity × 10Eros Max PRISM INT8**はRef2VAで手動選択して検証しました。
- 同じ10Eros Max系でもファイルによって対応が異なります。PRISMは対象 200 層すべてがConvRot INT8でした。別の[10Eros Max FL2VA混在版](docs/BENCHMARKS.md#derivative-files) は 30 層がBF16のため、読み込み前に除外されました。
- BF16版、NVFP4版、対象層にBF16が混在する動画モデルは対象外です。この制限は共通のQwenやVAEには適用しません。

[判定条件と手動選択](docs/GUIDE_JA.md#derivatives) · [検証したファイルの識別情報](docs/BENCHMARKS.md#parity)

</details>

### 4. ComfyUIを起動する

Windowsポータブル版では、`python_embeded`と`ComfyUI`が並ぶフォルダでPowerShellを開きます。まずは通常の起動例を使ってください。

```powershell
.\python_embeded\python.exe -s .\ComfyUI\main.py --windows-standalone-build
```

起動ログに`DynamicVRAM support detected and enabled`と表示されたら、ブラウザを再読み込みします。KitchenとSparkはPlannerの「計算方式」で選べます。

実測表と条件を揃える場合は[検証別の起動例](docs/GUIDE_JA.md#launch)を確認してください。直近の長尺Kitchen試験ではFL2VAでも`--use-ck-attention --fast-disk`を使いました。画像や音声を使うFL2VAの工程別RAM表示には、ほかの条件に加えて`--fast-disk`が必要です。

### 5. 作例を開いて実行する

次のいずれかのJSONをComfyUIにドラッグします。最初は **864×480、124 フレーム（約 5.2 秒）、20 ステップ、Spark、Spectrum OFF**のまま試せます。

| モデルと入力 | 開く作例 | 最初に試す設定とプロンプト |
|---|---|---|
| FL2VA・テキスト | [通常生成](example_workflows/h3_spark_spectrum_off_ui.json) | 先頭・末尾画像は空のまま。`夕暮れの川沿いを一人の女性がゆっくり歩く。横から追うカメラ。` |
| Ref2VA・静止画 | [画像参照](example_workflows/h3_ref2va_image_ui.json) | 「参照画像 1」に人物の画像を設定。`<Picture 1> の人物が夕暮れの川沿いを歩く。` |
| Ref2VA・動画 | [動画の逐次読み込み](example_workflows/h3_ref2va_stream_auto_ui.json) | 24 fps・5 フレーム以上のローカル動画を 1 本選択。`<Video 1> の動きに合わせて人物が歩く。` |

「モデル選択」で生成モデルと共通の 3 ファイルを確認し、「プロンプト」に文章を入力してキューに投入します。音声ガイドと追加LoRAは空のままで構いません。完了すると`ComfyUI/output/`に音声付きMP4が保存されます。

比較するときは「シード」の生成後の動作を`randomize`から`fixed`に変更し、両方に同じシードを入力します。7 作例とも初期設定では実行ごとにシードが変わります。

## 計算方式と作例の選び方

| 設定 | どんなときに使う？ |
|---|---|
| **Spark** | 最初の試走や、特に高解像度・長尺で時間を短くしたいとき。対象の層で計算する範囲を絞ります。 |
| **Kitchen** | すべての位置を対象にAttentionを計算したいとき。Sparkとは映像や音声が変わることがあります。 |
| **Spectrum** | どちらの方式にも追加できる高速化設定。一部のステップを予測で補います。出力とRAM使用量が変わる場合があるので、最初はOFFを勧めます。 |

| やりたいこと | 開くワークフロー |
|---|---|
| FL2VAでテキストや先頭・末尾画像から生成する | [Spark](example_workflows/h3_spark_spectrum_off_ui.json) · [Kitchen](example_workflows/h3_kitchen_spectrum_off_ui.json) |
| FL2VAでSpectrumの高速化を試す | [Spark ＋ Spectrum](example_workflows/h3_spark_spectrum_on_ui.json) · [Kitchen ＋ Spectrum](example_workflows/h3_kitchen_spectrum_on_ui.json) |
| Ref2VAで静止画を参照する | [画像参照](example_workflows/h3_ref2va_image_ui.json) |
| Ref2VAで長い動画や複数の素材を参照する | [動画を 1 本ずつ読み込む](example_workflows/h3_ref2va_stream_auto_ui.json) |
| Ref2VAで短い低解像度の動画を画像として扱う | [全フレームをRAMに展開する](example_workflows/h3_ref2va_video_ui.json) |

- **追加LoRA**は蒸留LoRAも選べます。強度、ステップ数、サンプラーは配布元の推奨に合わせて手動で設定してください。
- **Ref2VA**は画像 9 枚、動画 3 本まで参照できます。プロンプトでは `<Picture 1>` や `<Video 1>` と指定します。動画は 24 fpsで 5 フレーム以上が必要です。動画の音声は使いません。[参照素材の指定方法](docs/GUIDE_JA.md#references)

## メモリ使用量と出力の比較

以下はRTX 4070 Ti SUPER、ComfyUI 0.49.0、24 fps、20 ステップ、Spectrum OFFでの実測です。表の数値はComfyUIプロセスで観測したピークです。GPU全体の使用量や動作に必要な最低容量とは異なります。

出力の一致は同じ計算方式・同じ入力で比較した結果です。[測定条件と再現手順](docs/BENCHMARKS.md#reproduce)

### Kitchenの 3 経路で同じ動画を生成する

**2560×1440・124 フレームで、両モデルとも 3 経路すべてが標準ComfyUIのKitchenとビット単位で一致しました。** 表は専用VRAMのピークと生成時間です。「標準」は本キットの省メモリ処理を使いながら、Attentionを分割せずに実行します。

| Kitchenの経路 | FL2VA・テキストのみ | Ref2VA・画像 9 枚＋動画 3 本 |
|---|---:|---:|
| 標準 | 12,882 MiB・51分54秒 | 13,744 MiB・57分24秒 |
| GPU内分割 | 6,130 MiB・58分34秒 | 6,480 MiB・60分18秒 |
| RAM退避 | 4,325 MiB・72分15秒 | 4,515 MiB・70分02秒 |

この環境で余白を既定の 2,048 MiBにすると、FL2VAは標準、Ref2VAはGPU内分割を選びます。経路ごとの比較では余白を変えました。Ref2VAの標準は余白 1,024 MiBでの測定です。ほかのアプリの使用状況によっては、実行直前の空き確認で停止します。

[標準ComfyUIとの比較と照合範囲](docs/BENCHMARKS.md#kitchen-routes) · [VRAM・物理RAMの予測と実測](docs/RESULTS.md#kitchen-estimates)

### 長い動画の計測例（362 フレーム・約 15.1 秒）

KitchenとSparkで、それぞれRAM退避を自動選択したときの実測です。参照動画を縮小した場合は、処理に使ったサイズも示します。[Kitchenの詳細](docs/RESULTS.md#kitchen-offload) · [Sparkの詳細](docs/RESULTS.md#qhd-362f) · [逐次参照の詳細](docs/RESULTS.md#stream)

| モデルと参照素材 | Attention | 出力サイズ | 専用VRAM | 物理RAM | 生成時間 |
|---|---|---|---:|---:|---:|
| **FL2VA**（テキストのみ） | Kitchen（並行転送） | 2560×1440 | 9,796 MiB | 31,444 MiB | 7時間00分33秒 |
| **FL2VA**（テキストのみ） | Spark | 2560×1440 | 11,503 MiB | 30,148 MiB | 2時間13分18秒 |
| **Ref2VA**（画像 9 枚＋256×144・56 フレームの動画 3 本） | Spark | 2560×1440 | 11,735 MiB | 30,877 MiB | 2時間34分39秒 |
| **Ref2VA逐次参照**（画像 9 枚＋**2560×1440・362 フレームの動画 2 本** → 参照時に 992×544 に縮小） | Spark | 1920×1088 | 11,554 MiB | 30,449 MiB | 4時間42分03秒 |
| **Ref2VA逐次参照**（画像 9 枚＋**2560×1440・362 フレームの動画 3 本** → 参照時に 800×448 に縮小） | Spark | 1920×1088 | 13,378 MiB | 30,427 MiB | 4時間50分53秒 |

2560×1440 の動画を 3 本参照したときは、GPU全体の空きが最小 1,112 MiBまで減りました。他のアプリの使用量によっては生成前に停止します。362 フレームのRef2VAでは、標準ComfyUIとの完成動画の一致は未確認です。

<details>
<summary>KitchenとSparkの概算精度・長尺の速度・並行転送</summary>

### 小さい解像度でのKitchenの見積もり

864×480 のFL2VAで、専用VRAMのピークは **概算 3,584 MiB、実測 3,570 MiB**でした。ComfyUIの標準モデル 2 種と派生モデル 3 種を使った 7 条件で、概算と実測の平均絶対誤差は **1,279 → 290 MiB**に縮まりました。7 条件とも同じモデルの標準ComfyUIと出力がビット単位で一致しました。

改善したのは予測精度です。予算内で選べる経路が変わることがあります。概算には推定マージンと利用者の余白を含みません。[7 条件の内訳と適用範囲](docs/RESULTS.md#kitchen-small)

### KitchenのRAM退避にかかる時間

RAMへの転送中に次の計算を進めます。Plannerが対応するRAM退避経路を選ぶと自動で有効になります。

| FL2VA・テキストのみ・20 ステップ | 転送を順番に実行 | 転送と計算を並行 | 専用VRAMのピーク（両方式） |
|---|---:|---:|---:|
| 1920×1088・124 フレーム | 27分44秒 | **23分16秒** | 3,956 MiB |
| 1536×864・362 フレーム | 1時間10分59秒 | **1時間03分28秒** | 4,421 MiB |
| 2560×1440・362 フレーム | **6時間45分57秒** | 7時間00分33秒 | 9,796 MiB |

3 条件とも、順次転送と並行転送でMP4全体がビット単位で一致しました。上の 2 条件では標準ComfyUIのKitchenとも全フレーム・音声が一致しました。2560×1440 ではRAM退避同士を比較しました。

**2560×1440 での速度**　並行転送は全編で **3.6% 長く**かかりました。同じ入力で最初のステップの先頭 3 層だけを測り直すと、現行方式のAttention処理は従来方式より平均 2.83% 短く、各層の出力も一致しました。全編は各方式 1 回の測定で、他のアプリのGPU負荷が異なるため、時間差の原因は特定できていません。[実測とメモリの内訳](docs/RESULTS.md#kitchen-offload) · [ステップ別の負荷と追加検証](docs/RESULTS.md#kitchen-transfer-timing)

### Kitchenで約 15 秒の動画を作るとき

FL2VAの標準経路では、最初のステップと 2 ステップ目以降で必要なVRAMを分けて見積もります。362 フレーム・20 ステップで自動選択を試した結果です。

| 入力 | 専用VRAMの概算 | 実測ピーク |
|---|---:|---:|
| 864×480・画像と音声ガイドなし | 5,248 MiB | 5,073.5 MiB |
| 1376×768・先頭と末尾の画像＋30 秒の音声ガイド | 11,520 MiB | 11,351.6 MiB |
| 1536×864・画像と音声ガイドなし | 13,504 MiB | 13,361.6 MiB |

全 3 条件で、同じ入力の標準ComfyUIと全 20 ステップ、全 362 フレーム、音声PCMがビット単位で一致しました。表の概算に推定マージンと利用者の余白は含みません。[適用条件](docs/GUIDE_JA.md#kitchen-stock) · [実測と予測誤差](docs/RESULTS.md#kitchen-long)

**大きな動画で予算が厳しいとき**　1536×864・362 フレームでは、GPU内分割で 6,298 MiB、RAM退避で 4,421 MiBまで専用VRAMを抑え、両方とも標準ComfyUIと出力が一致しました。GPU内分割と比べて、RAM退避では物理RAMを約 1.9 GiB多く使い、生成時間も延びました。

**2560×1440・362 フレーム（約 15 秒）** のテキストのみの動画では、PlannerがRAM退避を自動選択し、並行転送で 20 ステップを完走しました。専用VRAMは概算 9,824 MiBに対して実測 **9,796 MiB**でした。物理RAMのピークは順次転送で 31,446 MiB、並行転送で 31,444 MiBでした。

同じ予算（13,815 MiB）で、311 フレームはGPU内分割（実測 13,130 MiB）、328 フレームはRAM退避（実測 9,043 MiB）を自動選択しました。2560×1440 の 3 条件では標準ComfyUIとの全編比較は行っていません。[経路の選択と照合範囲](docs/RESULTS.md#kitchen-full)

**生成前のメモリ確認**　最終層の事前テスト（PreGate）で一時的に増えるPrivate Bytesも、準備工程の概算に含めます。362 フレームの準備工程では概算 13,248 MiB、実測は順次転送で 13,139 MiB、並行転送で 13,136 MiBでした。[メモリの見方と検証結果](docs/RESULTS.md#pregate-private)

### Sparkは解像度と尺でメモリの使い方が変わります

FL2VAで参照なし、20 ステップ、Spectrum OFFの場合、**2560×1440・124 フレーム**では標準経路の概算が **11,074 MiB**、実測が **10,991 MiB**でした。362 フレームに延ばすと、検証機の予算ではRAM退避を選びます。この条件での概算は **11,535 MiB**、実測は **11,503 MiB**です。

別の 6 条件では、同じ入力を使った標準ComfyUIと全フレーム・音声がbit一致しました。最長の 3,592 フレームは 224×224 での動作確認です。[解像度・VRAM容量別の選択例](docs/RESULTS.md#spark-phases) · [比較条件](docs/BENCHMARKS.md#spark-phases)

</details>

<details>
<summary>標準モデル・派生モデルの出力比較とRef2VAの解像度別実測</summary>

### 標準モデルと派生モデルの出力比較

**標準ComfyUIと本キットで同じモデル、入力、シード、計算方式を使い、全 8 組で出力がビット単位で一致しました。** 864×480・124 フレームで、全 20 ステップのモデル出力とlatent、全フレーム、音声PCMを照合しました。表は専用VRAMのピーク（MiB、標準 → 本キット）です。

| 検証モデル | ローダー・入力 | Kitchen | Spark |
|---|---|---:|---:|
| PinkCherry v1.8 Hybrid | FL2VA・テキストのみ | 13,971 → 3,570 | 13,811 → 3,608 |
| DaSiWa V5XS | Ref2VA・画像9枚＋動画3本 | 14,072 → 3,738 | 13,784 → 3,608 |
| 標準FL2VA | FL2VA・テキストのみ | 13,803 → 3,570 | 13,745 → 3,608 |
| 標準Ref2VA | Ref2VA・画像9枚＋動画3本 | 14,032 → 3,862 | 13,963 → 3,798 |

この表のKitchenは 2 分割＋RAM退避、Sparkは標準経路での実測です。自動選択で別の経路が選ばれると、メモリ使用量も変わります。

**VRAMが減っても、物理RAMが増える場合があります。** KitchenではPinkCherryが 13.30 → 25.20 GiB、標準Ref2VAが 40.36 → 25.70 GiBでした。[全 8 組のRAM使用量と再現条件](docs/BENCHMARKS.md#parity)

### Singularity × 10Eros Max PRISM INT8（Ref2VA）

**KitchenとSparkの各 3 経路（計 6 通り）で、それぞれ同じ方式を使った標準ComfyUIと出力がビット単位で一致しました。** 画像 9 枚と動画 3 本を参照し、864×480・124 フレーム・20 ステップ、Spectrum OFFで比較しました。

各欄は「標準ComfyUI → Planner」の順です。各条件を 1 回ずつ測定しました。

| Plannerの経路 | 専用VRAMのピーク | 物理RAMのピーク | 生成時間 |
|---|---:|---:|---:|
| Kitchen・標準 | 14,070 → 3,570 MiB（74.6% 減） | 16.87 → 24.78 GiB | 4分15秒 → 4分37秒 |
| Kitchen・GPU内分割 | 14,070 → 3,570 MiB（74.6% 減） | 16.87 → 24.90 GiB | 4分15秒 → 6分56秒 |
| Kitchen・RAM退避 | 14,070 → 3,570 MiB（74.6% 減） | 16.87 → 25.24 GiB | 4分15秒 → 8分29秒 |
| Spark・標準 | 14,264 → 3,738 MiB（73.8% 減） | 16.95 → 25.02 GiB | 4分02秒 → 4分19秒 |
| Spark・GPU内分割 | 14,264 → 3,878 MiB（72.8% 減） | 16.95 → 25.03 GiB | 4分02秒 → 6分04秒 |
| Spark・RAM退避 | 14,264 → 3,674 MiB（74.2% 減） | 16.95 → 25.28 GiB | 4分02秒 → 7分29秒 |

試験機ではKitchen、Sparkともに **標準経路** が自動で選ばれ、各方式の 3 経路で最速でした。KitchenのRAM退避では、標準経路に比べてサンプリング中の専用VRAMが 3,398 MiBから 2,023 MiBに減りました。生成全体のピークはサンプリング後にあり、3 経路とも 3,570 MiBでした。

**1920×1088・362 フレーム** はKitchenのGPU内分割で音声付きの生成を完走しました。専用VRAMのピークは 9,495 MiBでした。この解像度では標準ComfyUIとの比較とSparkの検証は行っていません。

[比較条件と照合範囲](docs/BENCHMARKS.md#prism) · [時間・メモリの実測](docs/RESULTS.md#prism)

### Ref2VAの解像度別比較（124 フレーム）

画像 9 枚と動画 3 本を参照した別の計測です。同じ計算方式で比較した 4 組すべてで、全ステップの出力、全フレーム、音声PCMが一致しました。[計測条件](docs/BENCHMARKS.md#resolution)

| 出力解像度 | Attention | 標準ComfyUIの専用VRAM | 本キットの専用VRAM | 生成時間（標準ComfyUI → 本キット） |
|---|---|---:|---:|---:|
| 864×480 | Spark | 13,963 MiB | **3,830 MiB** | 4分23秒 → 4分39秒 |
| 864×480 | Kitchen | 14,032 MiB | **3,894 MiB** | 4分30秒 → 8分30秒 |
| 1376×768 | Spark | 13,940 MiB | **4,853 MiB** | 7分27秒 → 8分00秒 |
| 1920×1088 | Spark | 14,019 MiB | **7,461 MiB** | 15分15秒 → 14分38秒 |

</details>

<details>
<summary>RAM使用量と、画像・音声・参照素材による違い</summary>

### PCのRAMはどれくらい使う？

Plannerの **「RAM概算（ComfyUI）」** は、ComfyUIが物理メモリ上で使う量（Working Set）のピークを示します。「計算の内訳」では、生成準備・ステップ 1・ステップ 2 以降の概算と、プロセス専用のコミット量（Private Bytes）を確認できます。両指標は重なるため、足し合わせません。OSや他のアプリが使う分は別に確保してください。

参照素材を使わないテキストのみの 864×480 の 4 条件で確認しました。**物理RAMの平均絶対誤差は 33 MiB、Private Bytesは 174 MiB**でした。4 条件とも、同じ計算方式の標準ComfyUIと出力がビット単位で一致しました。実測が概算を上回る場合もあります。

[表示の読み方](docs/GUIDE_JA.md#ram-estimates) · [既存 95 本の再計算と追加 4 条件の実測](docs/RESULTS.md#ram-phases)

### FL2VAに先頭・末尾画像を使う場合

先頭だけ、末尾だけ、両方を指定したときも、KitchenとSparkで画像処理に必要なメモリを見積もります。処理の途中で同じメモリを再利用できる場合は、その分を概算に反映します。

864×480・124 フレーム・20 ステップの 4 条件で、同じ計算方式の標準ComfyUIと出力がビット単位で一致しました。ピークの平均絶対誤差は **専用VRAM 43.2 MiB、物理RAM 20.2 MiB、Private Bytes 34.9 MiB**でした。うち 2 条件は式の調整にも使っています。最大 2560×1440 の追加計測は最初の 1 ステップまでです。

[適用条件](docs/GUIDE_JA.md#fl2va-memory) · [4 条件の実測と高解像度での工程別比較](docs/RESULTS.md#fl2va-frames)

### FL2VAに音声ガイドを使う場合

動画に使うのが数秒でも、ComfyUIは音声ファイルを最後までエンコードします。Plannerはキュー投入後に、音声全長の処理に必要なメモリと、使用区間を反映したサンプリングに必要なメモリを分けて見積もります。

864×480・124 フレーム・20 ステップで、3〜30 秒の音声を使った 4 条件すべてが、同じ計算方式の標準ComfyUIとビット単位で一致しました。ピークの平均絶対誤差は **専用VRAM 67.2 MiB、物理RAM 24.4 MiB、Private Bytes 42.1 MiB**でした。4 条件とも式の調整に使った入力で再測定しています。

[長さの上限と開始位置](docs/GUIDE_JA.md#audio-guide-memory) · [4 条件の実測と高解像度での追加計測](docs/RESULTS.md#audio-guide)

### Ref2VAに画像や動画を使う場合

参照素材を含めた概算は**キュー投入後**に確認できます。長い動画を複数使うときは、[1 本ずつ読み込むワークフロー](example_workflows/h3_ref2va_stream_auto_ui.json)がおすすめです。動画の全フレームを同時にRAMに置かずに済みます。抽出した画像やQwenの処理に必要なメモリは、本数や解像度によって増えます。

画像 1 枚、動画 1 本、画像 9 枚＋動画 3 本を使った計 4 条件（864×480・124 フレーム・20 ステップ）で、同じ計算方式の標準ComfyUIと出力がビット単位で一致しました。**物理RAMのピークの平均絶対誤差は 88.8 → 25.2 MiB**、ステップ 1 の専用VRAMは 414.8 → 182.3 MiBに縮まりました。4 条件とも生成全体のVRAM予測は変わっていません。

[入力とメモリの関係](docs/GUIDE_JA.md#ref2va-memory) · [実測 4 条件と既存 45 件の再計算](docs/RESULTS.md#ref2va-inputs)

</details>

## 困ったときは

- **Qwen VBAR W2やcuBLASLtで停止する**　[DynamicVRAMとPyTorchの確認手順](docs/GUIDE_JA.md#runtime-check)で起動ログとDLLを確認します。
- **赤枠のノードがある**　読み込めないノードがあるときは、キットの 3 フォルダと外部ノード 2 つの配置を確認します。モデルが見つからないときは「モデル選択」でファイルを選び直します。
- **キュー履歴が完了でも動画が見当たらない**　「判定レポート」で停止理由を確認します。VRAMの空き不足なら他のGPUアプリを閉じ、予算超過なら解像度かフレーム数を下げます。
- **参照動画の読み込み後に停止する**　`video_width_limit=608`のような提案が出たら、縮小してもよい場合に限り「参照パック」の詳細設定にその値を入力して再実行します。自動での再試行はありません。
- **Ref2VAが実行後も黄色のまま**　参照を反映して予算内でも、概算が暫定値であることを黄色で示します。停止の有無は「判定レポート」で確認します。

[症状別の対処方法](docs/GUIDE_JA.md#troubleshooting)

## 関連ドキュメント

| 読みたい内容 | 参照先 |
|---|---|
| 導入の詳細、モデル配置、Ref2VA素材のつなぎ方、Plannerの主な設定・色の見方、トラブル対処 | [**ユーザーガイド (`docs/GUIDE_JA.md`)**](docs/GUIDE_JA.md) |
| Sparkの工程ごとの概算・実測と予算別の経路選択 | [実生成 6 件](docs/spark-phases.csv) · [予算別の試算 30 件](docs/spark-budgets.csv) |
| Kitchenの経路別比較、解像度や参照素材によるメモリ使用量の違い、予測精度 | [実測データ総覧](docs/RESULTS.md) · [Kitchenの概算 7 件](docs/kitchen-small.csv) · [Kitchen比較 16 件](docs/kitchen-routes.csv) · [PRISM 9件](docs/prism.csv) · [解像度・参照別 46 件](docs/benchmarks.csv) |
| ComfyUI標準経路（Stock）との同一seedペア比較、出力一致範囲、計測条件と制限 | [**標準経路との比較 (`docs/BENCHMARKS.md`)**](docs/BENCHMARKS.md) |
| 不具合報告のテンプレート、リポジトリ構成、`check_release.py`の実行、CUDA DLLの再ビルド | [**開発・不具合報告 (`CONTRIBUTING.md`)**](CONTRIBUTING.md) |
| ライセンス適用範囲（GPL-3.0-or-later / Apache-2.0 / CUDA Runtime / 外部依存）と改変履歴 | [**ライセンスと謝辞 (`NOTICE.md`)**](NOTICE.md) · [**GPL本文 (`LICENSE`)**](LICENSE) |
| English documentation (Quick Start, Full User Guide) | [**English README (`README_EN.md`)**](README_EN.md) · [**English User Guide (`docs/GUIDE_EN.md`)**](docs/GUIDE_EN.md) |
