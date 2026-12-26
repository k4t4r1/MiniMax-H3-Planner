# メモリ使用量・生成時間・予測精度の実測データ

[KitchenのRAM退避の転送方法と実測時間](#kitchen-offload)、[Kitchenの 2560×1440 完走結果](#kitchen-full)、[Kitchenの標準経路での 362 フレーム生成](#kitchen-long)、[FL2VAの音声ガイド](#audio-guide)、[Ref2VAの参照素材とメモリ](#ref2va-inputs)、[FL2VAの先頭・末尾画像を使った検証](#fl2va-frames)、[RAMの工程別概算と実測](#ram-phases)、[Sparkの解像度別の試算と実測](#spark-phases)、[Kitchenの低解像度での概算 7 件](#kitchen-small)、[Kitchenの 3 経路の比較 16 件](kitchen-routes.csv)、[PRISMの追加試験 9 件](prism.csv)、[解像度や参照素材を変えた 46 件](benchmarks.csv) を別々に掲載しています。[標準モデルと派生モデルの 8 組](BENCHMARKS.md#parity) も別の試験です。Kitchenの計算環境が異なるため、CSVのハッシュは各計測時の出力を識別するために使ってください。

[トップ（README）](../README.md) · [ユーザーガイド](GUIDE_JA.md) · [標準経路（Stock）との比較検証](BENCHMARKS.md) · [解像度・参照別 46 件CSV](benchmarks.csv) · [PRISMの実測](#prism) · [English Summary](#english-summary)

> **計測環境**　NVIDIA RTX 4070 Ti SUPER 16 GB、Windows x64、24 fps、通常 20 ステップ。[Kitchenの経路別の概算と実測](#kitchen-estimates) と[Sparkの検証](#spark-phases) は計測条件が異なります。各表に記載した条件で比較してください。
> 1. [2560×1440 動画の逐次読み込み参照（Ref2VA · 1920×1088 · 362f）](#stream)
> 2. [2560×1440 · 362フレーム（約15秒）生成と動画参照方式の負荷比較](#qhd-362f)
> 3. [FL2VA · 124フレーム（4 解像度 × 8 設定の比較）](#fl2va-124f)
> 4. [`benchmarks.csv`の見方とカラム定義](#csv-guide)

<a id="memory"></a>
[起動オプションと再現方法](BENCHMARKS.md#reproduce) · [ディスク設定別のRAM概算 51 件](storage-estimates.csv) · [Launch options](GUIDE_EN.md#launch)

### 共通の計測ルールと表の単位

- **メモリ単位（すべてMiB）:** Windows上でComfyUIプロセス単体を約 0.1 秒間隔でサンプリングした最大値です（瞬間的なピークを取りこぼす場合があります）。
  - `専用VRAM`: プロセス専用GPUメモリ（Dedicated GPU Memory）
  - プライベートコミット量（ピーク） / Private Bytes
  - 物理RAM使用量（ピーク） / Working Set
  - **上記 3 列は別種の指標であり、足し合わせません。**

物理RAM使用量（ピーク）は、ComfyUIが物理メモリ上に持つ領域（Working Set、共有分を含む）の観測最大値です。プライベートコミット量（ピーク）は、プロセス専用にコミットされた領域（Private Bytes）の観測最大値で、物理メモリに載っていない分も含みます。**2つの値は重なるため、足し合わせません。**

解像度・参照別の`benchmarks.csv` 46件から標準ComfyUIの対照 4 件を除いた 42 件では、物理RAM使用量のピークは約 24.9〜33.4 GiB、プライベートコミット量のピークは約 27.0〜43.1 GiBでした。生成後に保持するメモリ量や、PC全体で必要な物理RAM容量とは異なります。

- **時間:** `Sampling`はサンプリング区間（秒）、`全体` はComfyUIで実行開始から完了までの所要時間（サーバー起動時間を除く）です。各行は 1 回の観測値（ハッシュ検証処理を含む）であり、別GPUや別環境でのメモリ・速度・出力一致を保証するものではありません。

---

<a id="kitchen-offload"></a>

## KitchenのRAM退避で転送と計算を並行した結果

[比較方法と一致判定](BENCHMARKS.md#kitchen-offload-method) · [各実行のCSV](kitchen-offload.csv)

FL2VA ConvRot INT8、テキストのみ、20 ステップ、Spectrum OFF。各条件で同じ入力と余白を使い、順次転送と並行転送を 1 回ずつ測りました。メモリはComfyUIプロセスの実測ピーク（MiB）です。

| サイズ・尺 | 転送 | 全体（秒） | Sampling（秒） | 専用VRAM | 物理RAM | Private Bytes |
|---|---|---:|---:|---:|---:|---:|
| 1920×1088・124f | 順次 | 1,663.542 | 1,591.751 | 3,955.53 | 26,677.68 | 30,907.92 |
| 同上 | 並行 | 1,395.914 | 1,348.991 | 3,955.53 | 26,672.62 | 30,907.91 |
| 1536×864・362f | 順次 | 4,259.244 | 4,168.010 | 4,421.25 | 27,652.48 | 32,455.73 |
| 同上 | 並行 | 3,807.882 | 3,722.888 | 4,421.24 | 27,651.90 | 32,499.40 |
| 2560×1440・362f | 順次 | 24,357.276 | 24,120.310 | 9,795.90 | 31,445.70 | 41,628.21 |
| 同上 | 並行 | 25,232.509 | 24,994.643 | 9,795.90 | 31,444.46 | 41,631.58 |

**生成時間**　並行転送で 1920×1088 は 16.1%、1536×864 は 10.6% 短縮しました。一方、2560×1440 は 875.2 秒（3.59%）長くかかり、うち 874.3 秒がサンプリングの差でした。ステップ 1〜8 は計 135.8 秒短く、9〜20 は計 1,010.1 秒長くなりました。別日の測定で他のアプリのGPU負荷にも差があり、転送方法だけの影響は切り分けられていません。

**メモリ**　3 条件とも固定RAMバッファの大きさは転送方法によらず、終了時に解放されました。Private Bytesは 1536×864 で 43.7 MiB、2560×1440 で 3.4 MiB増加しました。2560×1440 の専用VRAMは両方式とも 9,795.898 MiBで、物理RAM使用量は並行転送で 1.2 MiB減りました。

**出力の一致**　3 組とも、全 20 ステップの映像・音声のモデル出力とlatent、全フレーム、音声PCM、MP4ファイル全体が順次転送と並行転送で一致しました。上の 2 組では標準ComfyUIのKitchenとも各ステップ、映像、音声が一致しました。2560×1440 では標準経路の概算が予算を超え、標準との比較は行っていません。参照入力と派生モデルでの並行転送の効果は未測定です。

**English** — Overlap cut total time by 16.1% at 1920×1088 and 10.6% at 1536×864. At 2560×1440 it took 875.2 seconds longer (+3.59%), including 874.3 extra seconds in sampling. Each configuration ran once under different background GPU loads. All three pairs matched through 20 steps, all frames, PCM and the entire MP4. Only the first two pairs had stock Kitchen controls. At 2560×1440 both transfers peaked at 9,795.898 MiB of dedicated VRAM. Overlap reduced peak Working Set by 1.2 MiB and raised peak Private Bytes by 3.4 MiB.

<a id="kitchen-transfer-timing"></a>

### 2560×1440・362 フレームで時間差が出た区間

[ステップ別の記録](kitchen-offload-steps.csv) · [先頭 3 層の記録](kitchen-offload-layers.csv) · [測定方法と照合範囲](BENCHMARKS.md#kitchen-transfer-method)

**全編の記録**　上の 2 本の時間差 875.2 秒のうち、873.2 秒はモデル計算の区間で生じました。下表は各ステップのモデル計算だけを合計しています。負荷は、ComfyUIと同じGPUエンジンを使った他プロセスの使用率です。

| ステップ | 順次（秒） | 並行（秒） | 並行 − 順次（秒） | 他プロセスの負荷（順次 → 並行） |
|---|---:|---:|---:|---:|
| 1〜8 | 9,860.0 | 9,724.3 | −135.7 | 6.75% → 4.53% |
| 9〜14 | 7,057.2 | 7,778.8 | +721.6 | 1.47% → 6.52% |
| 15〜20 | 7,187.8 | 7,475.2 | +287.4 | 2.63% → 4.54% |

![ステップ別のモデル計算時間と他プロセスのGPU負荷。並行転送で時間が延びた 9〜14 ステップでは外部負荷も上昇](images/kitchen-offload-steps.svg)

9〜14 ステップでは、並行転送時の平均GPUクロックは順次転送時より高く、PCIeは両方式ともGen3 ×8 でした。他プロセスの負荷と計算時間には強い相関がありましたが、負荷が異なる別日の各 1 回の測定から、遅れの何秒分が外部負荷によるものかは分かりません。

**先頭 3 層の追加試験**　同じ入力のステップ 1 で、Attentionの処理時間を層ごとに測りました。1 回に処理するクエリ（Q）の行数と転送方法の影響を見分けるため、比較用に 2,048 行の順次転送も試しました。表の 3 方式を手動で選ぶ設定はありません。

| Qの行数・転送方法 | 1 層目（秒） | 2 層目（秒） | 3 層目（秒） | 1 層平均（秒） |
|---|---:|---:|---:|---:|
| 4,096 行・順次（従来） | 25.161 | 25.105 | 24.813 | 25.026 |
| 2,048 行・順次（比較用） | 24.643 | 24.698 | 24.540 | 24.627 |
| 2,048 行・並行（現行） | 24.933 | 24.079 | 23.940 | 24.317 |

各層でAttention後の残差が 3 方式ともビット単位で一致しました。現行方式は従来方式より 3 層すべてで速く、平均時間が **2.83% 短縮**しました。Qを 2,048 行に揃えた比較では、並行転送は平均 1.26% 短縮しましたが、1 層目だけは 0.290 秒長くかかりました。後半の層やステップはこの追加試験に含まれません。

**English** — In the full 2560×1440 comparison, steps 9–14 accounted for 721.6 seconds of extra model time. Other processes used 1.47% of the same GPU engine during the sequential run and 6.52% during the overlapping run in that interval. These observations cannot establish how much of the delay came from background activity.

The separate test timed attention in the first three layers of step 1. Mean times per layer were 25.026 s for sequential transfers at 4,096 rows, 24.627 s for the test-only sequential variant at 2,048 rows and 24.317 s for the current overlap path at 2,048 rows. All three methods produced identical residuals at each layer. The 2.83% reduction compares the current and previous implementations over those layers only. At equal row counts, overlap reduced the mean by 1.26% but took 0.290 s longer in layer 1.

<a id="kitchen-long"></a>

## Kitchen標準経路での 362 フレーム生成

[適用条件](GUIDE_JA.md#kitchen-stock) · [計測方法](BENCHMARKS.md#kitchen-long-method) · [全体の実測値とハッシュ](kitchen-long.csv) · [各ステップのCSV](kitchen-long-steps.csv)

FL2VA、20 ステップ、24 fps、Spectrum OFFで 3 条件を検証しました。全条件でPlannerは標準経路を自動選択し、全ステップ、全フレーム、音声PCMが標準ComfyUIのKitchenとビット単位で一致しました。

| 条件 | ステップ | 補正前の概算 | 現行の概算 | Planner使用時の実測 | 現行の概算 − 実測 |
|---|---|---:|---:|---:|---:|
| 864×480・画像とガイドなし | 1 | 6,468 | 5,216 | 5,009.5 | +206.5 |
| 同上 | 2〜20 | 6,468 | 5,248 | 5,073.5 | +174.5 |
| 1376×768・先頭と末尾の画像＋音声 30 秒 | 1 | 12,372 | 11,424 | 11,223.5 | +200.5 |
| 同上 | 2〜20 | 12,372 | 11,520 | 11,351.6 | +168.4 |
| 1536×864・画像とガイドなし | 1 | 14,274 | 13,376 | 13,201.6 | +174.4 |
| 同上 | 2〜20 | 14,274 | 13,504 | 13,361.6 | +142.4 |

単位はMiB。専用VRAMの各区間の最大値です。3 条件とも全体のピークは 2 ステップ目以降にありました。1376×768 では音声ガイドを先頭から指定し、30 秒分をエンコードしたうえで動画に収まる 15.075 秒分を使いました。補正前の概算も標準経路に揃えた再計算値です。1536×864 では、実機の予算なら補正前はGPU内分割が選ばれました。計算式の変更によるメモリ節約量を示すものではありません。

| 条件 | 構成 | 専用VRAM | 物理RAM（Working Set） | Private Bytes | 所要時間 |
|---|---|---:|---:|---:|---:|
| 864×480 | 標準ComfyUI | 14,392.2 | 15,353.1 | 30,037.9 | 477.9 秒 |
| 864×480 | Planner | 5,073.5 | 25,439.1 | 30,774.8 | 462.4 秒 |
| 1376×768 | 標準ComfyUI | 14,842.1 | 24,600.8 | 39,263.5 | 2,262.0 秒 |
| 1376×768 | Planner | 11,351.6 | 26,085.1 | 37,891.9 | 2,282.4 秒 |
| 1536×864 | 標準ComfyUI | 14,349.0 | 24,432.2 | 38,976.6 | 3,118.7 秒 |
| 1536×864 | Planner | 13,361.6 | 25,622.6 | 39,340.7 | 3,081.9 秒 |

各構成 1 回の測定です。メモリはプロセスごとの最大値で、各列のピーク時刻は異なります。3 条件ともPlanner使用時の専用VRAMが減り、物理RAMは増えました。特に 864×480 では物理RAMが約 9.85 GiB多くなっています。

**English** — All three 362-frame FL2VA runs matched stock Kitchen across all 20 steps, frames and PCM audio. Peak estimates exceeded measured dedicated VRAM by 174.5 MiB at 864×480, 168.4 MiB at 1376×768 and 142.4 MiB at 1536×864. The 1376×768 test used both frame inputs and 15.075 seconds of a 30-second audio guide. Planner used less dedicated VRAM and more physical RAM in all three comparisons. Each configuration ran once. The first table compares estimates for the same inputs. The second compares measured process peaks and elapsed times.

<a id="kitchen-tiled"></a>

## KitchenのGPU内分割とRAM退避

[予算の例](GUIDE_JA.md#kitchen-tiled) · [計測方法](BENCHMARKS.md#kitchen-tiled-method) · [6 件のCSV](kitchen-tiled.csv) · [48 ステップのCSV](kitchen-tiled-steps.csv)

**純正との完走比較**　FL2VA、画像・音声ガイドなし、テキスト 44 トークン、1536×864・362 フレーム。上の標準経路と同じ対照を使用しました。両経路とも標準ComfyUIと全 20 ステップ、全フレーム、音声PCM、MP4内の映像・音声データがビット単位で一致しました。

| 経路 | 専用VRAM | 物理RAM（Working Set） | Private Bytes | 所要時間 |
|---|---:|---:|---:|---:|
| GPU内分割 | 6,297.5 | 25,740.3 | 32,425.7 | 3,553.6 秒 |
| RAM退避 | 4,421.2 | 27,652.5 | 32,455.7 | 4,259.8 秒 |

**2560×1440 の経路間比較**　両経路を比べるため、各尺とも 20 ステップの設定で 2 ステップ目の終了時に停止しました。モデル出力、latent、denoisedは両経路で一致しました。[自動選択で最後まで生成した結果](#kitchen-full) は別に掲載しています。

| フレーム数 | 経路 | 実測時の概算 | 現行式で再計算 | 実測ピーク | 再計算 − 実測 |
|---|---|---:|---:|---:|---:|
| 311 | GPU内分割 | 13,184 | 13,216 | 13,097.6 | +118.4 |
| 311 | RAM退避 | 8,640 | 8,672 | 8,562.4 | +109.6 |
| 328 | GPU内分割 | 13,792 | 13,824 | 13,793.6 | +30.4 |
| 328 | RAM退避 | 9,024 | 9,056 | 9,010.9 | +45.1 |

メモリ値はMiB。2560×1440 のピークは最初の 2 ステップの範囲です。328 フレームのGPU内分割で実測が概算を 1.6 MiB上回ったため、両経路とも確保単位 1 ページ分（32 MiB）を加えました。表の再計算にはこの補正を含みます。補正を決めたデータと同じ測定値を使っています。

実機の総量は 16,375 MiB、推定マージンは 512 MiB。余白を 2,048 MiBに揃えると、現行式では 311 フレームでGPU内分割、328 フレームでRAM退避を選択します。328 フレームでのGPU内分割は補正前に計測した結果です。RAM退避で物理RAMのピークは 311 フレームで約 4,541 MiB、328 フレームで約 4,783 MiB増えました。

**English** — Both routes matched stock Kitchen through all 20 steps, 362 frames and PCM audio at 1536×864. At 2560×1440 the table covers only the first two steps of each route. The 32 MiB allowance was calculated from these same measurements. [Budget example](GUIDE_EN.md#kitchen-tiled)

<a id="kitchen-full"></a>

### Kitchenの自動選択で最後まで生成した結果

2560×1440、FL2VA ConvRot INT8、テキストのみ（44 トークン）、24 fps、20 ステップ、Spectrum OFF。検証機の総量 16,375 MiBから利用者の余白 2,048 MiBと推定マージン 512 MiBを引いた 13,815 MiBを使って自動選択しました。3 種類の尺で完走し、保存した動画と音声を最後まで復号できました。[当初の 3 件](kitchen-tiled-full.csv) · [362 フレームの再検証を含む転送方法の比較](kitchen-offload.csv)

| フレーム | 実行経路 | 専用VRAM | 物理RAM | Private Bytes | 実行時間 |
|---:|---|---:|---:|---:|---:|
| 311 | GPU内分割 | 13,216 / 13,129.6 | 26,153 / 26,105.9 | 40,239 / 39,524.6 | 4:47:46 |
| 328 | RAM退避（順次） | 9,056 / 9,042.9 | 30,979 / 30,925.9 | 41,052 / 40,382.1 | 5:34:49 |
| 362 | RAM退避（順次） | 9,824 / 9,795.9 | 31,545 / 31,445.7 | 42,484 / 41,628.2 | 6:45:57 |
| 362 | RAM退避（並行） | 9,824 / 9,795.9 | 31,545 / 31,444.5 | 42,484 / 41,631.6 | 7:00:33 |

メモリはComfyUIプロセスの概算 / 実測ピーク（MiB）です。311 フレームでは実行直前に希望の余白が 153 MiB不足し、警告後に続行しました。GPU内分割の概算が 328 フレームでは予算を 9 MiB、362 フレームでは 1,289 MiB超えたため、いずれもRAM退避を選びました。

**362 フレームでの精度**　並行転送では、概算は実測より専用VRAMで 28.1 MiB、物理RAMで 100.5 MiB、Private Bytesで 852.4 MiB高くなりました。順次転送ではそれぞれ 28.1、99.3、855.8 MiBです。RAM退避用の固定バッファはどちらも 5,283.5 MiBでした。

**一致を確認した範囲**　311・328 フレームでは、先頭 2 ステップが同じ尺のGPU内分割とRAM退避の両方の記録に一致しました。362 フレームでは、RAM退避の順次転送と並行転送で全 20 ステップと保存したMP4全体が一致しました。いずれの尺でも標準ComfyUIとの全編比較は行っていません。

**English** — Each row shows estimated / observed process peaks in MiB and elapsed time. All four runs completed 20 steps and decoded successfully. The first two steps matched earlier tests of both routes at 311 and 328 frames. At 362 frames both offload methods matched through the entire MP4. With overlap, the estimates exceeded observed peaks by 28.1 MiB for VRAM, 100.5 MiB for Working Set and 852.4 MiB for Private Bytes. No 2560×1440 run here had a full stock control.

<a id="pregate-private"></a>

### 準備工程のPrivate Bytesと物理RAM

最終層の事前テスト（PreGate）では、映像の行数に応じて検査用のテンソルが大きくなります。準備工程のPrivate Bytesにこの山を含めた結果です。単位はMiB。最初の 3 行は保存済みの記録を再計算し、最後の行は今回の実行時に出た概算を使いました。

| 2560×1440 | 映像行数 | 補正前 | 現行概算 | 実測 | 概算 − 実測 |
|---|---:|---:|---:|---:|---:|
| 311 フレーム | 331,200 | 8,473 | 12,064 | 11,927.4 | +136.6 |
| 328 フレーム | 349,200 | 8,509 | 12,448 | 12,172.9 | +275.1 |
| 362 フレーム（途中計測） | 385,200 | 8,581 | 13,248 | 13,092.3 | +155.7 |
| 362 フレーム（順次転送で完走） | 385,200 | — | 13,248 | 13,138.8 | +109.2 |

[51 件のCSV](pregate-private.csv) · [計算方法と条件](BENCHMARKS.md#pregate-private-method)

並行転送を使った別の 362 フレーム完走時も、準備工程のPrivate Bytesは概算 13,248 MiBに対して実測 13,136.1 MiBでした。下の較正・検証集計には含めていません。

較正に使った 39 件と分けて、映像行数が 110,424 を超える 11 件を調べました。事前テスト中の実測に対して概算は 90.4〜275.1 MiB高く、311・328 フレームの再計算で生成全体のピーク予測に変化はありません。362 フレームの完走結果は、この 50 件に含めず追加で検証しました。短尺の 4 件では事前テスト後の処理が準備工程の予測を 5.5〜55.8 MiB上回りました。

328 フレームではステップ 11 の途中で物理RAM使用量が約 30,798 → 18,434 → 1,823 MiBと減少しました。低下時にPrivate Bytesはほぼ一定でした。Windowsの常駐ページ整理と整合しますが、発動元は不明です。必要メモリの比較には低下前を含む最大値を使っています。

**English** — Columns show video rows, previous and current preparation estimates, measured Private Bytes and signed error in MiB. We calibrated on 39 records. On 11 larger cases PreGate estimates exceeded measurements by 90.4–275.1 MiB. The separate 362-frame run used the updated estimator during generation. It predicted 13,248 MiB for preparation, 109.2 MiB above the measured peak. Four short runs exceeded the overall preparation estimate by 5.5–55.8 MiB after PreGate. Working Set dropped sharply during step 11 of the 328-frame run. The trigger is unknown. We report the peak over the full run.

<a id="audio-guide"></a>

## FL2VAの音声ガイドとピークメモリ

[入力方法](GUIDE_JA.md#audio-guide-memory) · [計測方法と一致判定](BENCHMARKS.md#audio-guide-method) · [完走 4 件](audio-guide.csv) · [ステップ 1 までの 2 件](audio-guide-step1.csv)

864×480・124 フレーム・20 ステップで **4 条件すべてが同じ方式の標準ComfyUIとビット単位で一致**しました。以下はPlanner使用時の値で、単位はMiB、差は概算から実測を引いた値です。両画像は先頭と末尾の画像を指します。

| 方式・画像 | 音声長 | 開始フレーム | 使用区間の長さ | 音声処理中の専用VRAM | 全体の概算 | 全体の実測 | 差 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Kitchen・なし | 3 秒 | 0 | 3 秒 | 1,041.7 | 3,584 | 3,569.8 | +14.2 |
| Kitchen・両画像 | 3 秒 | 24 | 3 秒 | 1,049.7 | 3,584 | 3,537.8 | +46.2 |
| Spark・両画像 | 15 秒 | 0 | 5.175 秒 | 2,169.8 | 3,712 | 3,607.8 | +104.2 |
| Spark・なし | 30 秒 | 24 | 4.175 秒 | 3,601.8 | 3,712 | 3,607.8 | +104.2 |

全体の専用VRAMは 4 件とも保存工程で最大になりました。30 秒のSparkでは音声処理との差は約 6 MiBです。入力や環境によっては音声の処理が最大になる可能性があります。

| 方式・音声 | 物理RAM概算 | 実測 | 差 | Private Bytes概算 | 実測 | 差 |
|---|---:|---:|---:|---:|---:|---:|
| Kitchen・3 秒・画像なし | 25,538 | 25,550.9 | −12.9 | 28,289 | 28,345.1 | −56.1 |
| Kitchen・3 秒・両画像 | 25,875 | 25,866.1 | +8.9 | 28,788 | 28,830.2 | −42.2 |
| Spark・15 秒・両画像 | 26,151 | 26,103.8 | +47.2 | 29,027 | 29,073.4 | −46.4 |
| Spark・30 秒・画像なし | 25,820 | 25,791.5 | +28.5 | 28,558 | 28,581.7 | −23.7 |

| 平均絶対誤差 | 補正前 | 補正後 |
|---|---:|---:|
| 専用VRAM | 680.5 | 67.2 |
| 物理RAM（Working Set） | 314.6 | 24.4 |
| Private Bytes | 569.8 | 42.1 |

これは同じ入力で比べた**概算誤差の変化**です。実際のメモリ消費を削減した量ではありません。4 条件とも式の調整と同じ入力で再測定しました。画像なしKitchenのPrivate Bytesは誤差の絶対値が 28.1 から 56.1 MiBに増えました。物理RAMとPrivate Bytesには重複があるため合算できません。

### 別の解像度・尺での追加計測

| 出力・条件 | 音声処理中の専用VRAM差 | ステップ 1 専用VRAM差 | ステップ 1 物理RAM差 | ステップ 1 Private Bytes差 |
|---|---:|---:|---:|---:|
| 1376×768・362 フレーム・Kitchen・両画像・30 秒 | +127.2 | +1,148.5 | +33.1 | −11.6 |
| 1920×1088・124 フレーム・Spark・画像なし・7.5 秒 | +119.2 | +220.5 | +13.8 | −46.3 |

この 2 件は音声ガイドの検証時にステップ 1 まで計測した記録です。表は当時の概算を使っています。1376×768 のKitchenは、後日[同じ入力で全 20 ステップを照合](#kitchen-long)しました。現行式ではステップ 1 の概算が 12,372 MiBから 11,424 MiBに変わっています。

**English** — All four 864×480 runs matched stock output on the same backend. Mean absolute peak errors fell from 680.5 to 67.2 MiB for dedicated VRAM, 314.6 to 24.4 MiB for Working Set and 569.8 to 42.1 MiB for Private Bytes. These are repeat measurements on calibration inputs. The two larger tests measured only the first step and preceding stages. The 1,148.5 MiB overestimate at step 1 predates the [full 362-frame Kitchen comparison](#kitchen-long).

---

<a id="ref2va-inputs"></a>

## Ref2VAの参照画像・動画とメモリ（2026-12-24）

[計測方法と適用条件](BENCHMARKS.md#ref2va-method) · [完走 4 件](ref2va-inputs.csv) · [ステップ 1 までの 6 件](ref2va-step1.csv) · [既存 45 件の再計算](ref2va-replay.csv)

### 標準ComfyUIと比較した 4 条件

864×480・124 フレーム・20 ステップ、Spectrum OFF。画像は 864×480、動画は 256×144・56 フレームで、動画は逐次読み込みです。全条件でキットの標準経路を使用しました。各セルは **予測 / 実測**（MiB）で、実測はキットを使ったComfyUIプロセスのピークです。

| 計算方式 | 参照画像 | 参照動画 | 専用VRAM | 物理RAM（Working Set） | Private Bytes | 標準ComfyUIと比較 |
|---|---:|---:|---:|---:|---:|---|
| Kitchen | 1 枚 | なし | 3,584 / 3,570 | 25,806 / 25,754 | 28,687 / 28,638 | ビット一致 |
| Spark | なし | 1 本 | 3,712 / 3,608 | 26,017 / 26,049 | 28,871 / 28,925 | ビット一致 |
| Kitchen | 9 枚 | 3 本 | 3,872 / 3,800 | 25,966 / 25,950 | 29,614 / 29,617 | ビット一致 |
| Spark | 9 枚 | 3 本 | 4,160 / 3,608 | 26,196 / 26,196 | 29,657 / 29,646 | ビット一致 |

**平均絶対誤差**は同じ実測値と補正前後の概算を比較し、丸める前の値から計算しました。下表の単位もMiBです。

| ピーク指標 | 補正前 | 補正後 |
|---|---:|---:|
| 準備時の物理RAM | 129.2 | 27.4 |
| 準備時のPrivate Bytes | 1,153.5 | 302.5 |
| ステップ 1 の専用VRAM | 414.8 | 182.3 |
| ステップ 2 以降の専用VRAM | 398.8 | 166.3 |
| 全体の専用VRAM | 185.7 | 185.7 |
| 全体の物理RAM | 88.8 | 25.2 |
| 全体のPrivate Bytes | 106.0 | 29.2 |

Kitchenで画像 9 枚と動画 3 本を使ったときの専用VRAMはQwenの処理中、他の 3 条件では動画の書き出し中に最大になりました。ステップごとの誤差は縮まりましたが、全体のVRAM予測は変わりませんでした。RAMの実測が予測を上回った幅は、物理RAMで最大 32 MiB、Private Bytesで最大 54 MiBです。これは概算の精度を比較する試験です。

### 参照を増やしたときの傾向

別の 6 件はステップ 1 で停止しました。参照処理は画像・動画のエンコードとQwenを含む区間です。各行は実測（MiB）で、完成動画の比較には含めません。

| 計算方式 | 画像 | 動画 | 総トークン数 | 参照処理の専用VRAM | ステップ 1 の専用VRAM |
|---|---:|---:|---:|---:|---:|
| Kitchen | 1 | 0 | 802 | 2,456 | 2,655 |
| Kitchen | 3 | 0 | 1,638 | 2,712 | 2,775 |
| Kitchen | 3 | 2 | 1,900 | 2,808 | 2,855 |
| Spark | 0 | 1 | 515 | 2,584 | 2,557 |
| Spark | 0 | 2 | 646 | 2,648 | 2,581 |
| Spark | 0 | 3 | 777 | 2,616 | 2,629 |

例えばSparkで動画を 1 本から 3 本に増やすと、ステップ 1 の専用VRAMは 72 MiB増えました。逐次読み込み時の参照処理のピークは 2 本のときが最大でした。素材の種類と計算方式を同時に変えた行同士から、画像と動画の負荷の差は切り分けられません。

### 既存の 45 件を同じ経路で再計算

式の調整に使ったKitchen 17件とSpark 28件です。今回の完走 4 件とは別に集計しました。

| 全体ピークの平均絶対誤差（MiB） | 補正前 | 補正後 |
|---|---:|---:|
| 専用VRAM | 748.9 | 645.9 |
| 物理RAM | 38.8 | 22.9 |
| Private Bytes | 87.3 | 66.8 |

専用VRAMの誤差はKitchenで 699.7 → 427.2 MiB、Sparkでは 778.7 MiBのままです。長尺動画でQwenの一時領域を再利用できるか確認できない記録では、最大 7,934 MiB高く見積もりました。準備時のPrivate Bytesは最大 1,250 MiB低く見積もった例もあります。

同じ入力で自動選択をやり直すと、1920×1088・124 フレームのKitchenで 2 件の選択が変わりました。1 件はRAM退避からGPU内分割、もう 1 件はGPU内分割から標準に変わりました。同条件で保存した [3 経路と標準ComfyUIの出力](kitchen-routes.csv)を再照合し、いずれもビット一致を確認しました。

**English** — At 864×480, 124 frames and 20 steps, all four cases matched stock ComfyUI on the same backend. Mean absolute error fell from 88.8 to 25.2 MiB for Working Set and from 106.0 to 29.2 MiB for Private Bytes. Step 1 VRAM estimates improved, while overall VRAM predictions stayed unchanged. Six step-only measurements and 45 calibration runs are reported separately. [Input handling](GUIDE_EN.md#ref2va-memory) · [Method](BENCHMARKS.md#ref2va-method)

---

<a id="fl2va-frames"></a>

## FL2VAの先頭・末尾画像を使った検証（2026-12-24）

[測定方法と一致判定](BENCHMARKS.md#fl2va-method) · [適用条件](GUIDE_JA.md#fl2va-memory) · [完走データCSV](fl2va-frames.csv) · [ステップ 1 までのデータCSV](fl2va-step1.csv)

### 864×480・124 フレーム・20 ステップ

4 条件ともPlannerは標準経路を選び、同じ計算方式の標準ComfyUIと各ステップ、全 124 フレーム、音声PCMがビット単位で一致しました。表は **概算 / 実測** の順で、単位はMiBです。専用VRAMは 4 条件とも動画保存時に最大になりました。

| 方式 | 入力画像 | 専用VRAM | 物理RAM（Working Set） | Private Bytes |
|---|---|---:|---:|---:|
| Kitchen | 先頭と末尾 | 3,584 / 3,537.8 | 25,777 / 25,767.8 | 28,700 / 28,742.6 |
| Kitchen | 先頭のみ | 3,584 / 3,569.8 | 25,761 / 25,758.9 | 28,610 / 28,617.4 |
| Spark | 先頭と末尾 | 3,712 / 3,671.8 | 26,049 / 26,013.0 | 28,984 / 28,921.8 |
| Spark | 末尾のみ | 3,712 / 3,639.8 | 26,033 / 25,999.4 | 28,913 / 28,885.6 |

専用VRAMの概算は実測を 14.2～72.2 MiB上回りました。Private BytesはKitchenで最大 42.6 MiB過小でした。物理RAMとPrivate Bytesは同じプロセスの異なる指標なので、足し合わせません。

### ピークの平均絶対誤差（MiB）

同じ実測値に対し、画像入力用の補正を加える前後の概算を比較しました。矢印は予測誤差の変化を示します。実際のメモリ使用量を削減した割合ではありません。

| 対象 | 専用VRAM | 物理RAM | Private Bytes |
|---|---:|---:|---:|
| 全 4 条件 | 676.5 → 43.2 | 370.3 → 20.2 | 557.9 → 34.9 |
| うち式の調整に使わなかった 2 条件 | 660.2 → 43.2 | 365.2 → 17.8 | 551.9 → 17.4 |

先頭と末尾の両方を指定した 2 条件は、式の調整に使った条件で再生成しました（`repeat`）。先頭のみと末尾のみの 2 条件は、式を決めてから測りました（`holdout`）。入力画像の組み合わせを全方式で網羅した結果ではありません。

### 高解像度での途中計測（Kitchen、先頭と末尾）

同じ 864×480 のPNG 2枚を使い、出力寸法を変えました。124 フレーム・20 ステップの設定で **ステップ 1 終了時に停止** し、その計測記録から補正後の概算を再計算しました。下表は工程別の専用VRAM（MiB）です。完走時のピークや出力一致はこの 3 件では判定していません。

| 出力寸法 | 経路 | Qwen補正前 → 補正後 / 実測 | ステップ 1 補正前 → 補正後 / 実測 |
|---|---|---:|---:|
| 1376×768 | 標準 | 4,301 → 4,032 / 3,857.8 | 6,351 → 5,454 / 4,895.5 |
| 1920×1088 | 標準 | 5,355 → 5,024 / 4,753.8 | 9,695 → 9,132 / 8,535.5 |
| 2560×1440 | GPU内分割 | 7,273 → 6,592 / 6,065.8 | 7,436 → 7,436 / 6,503.5 |

**English** — All four 864×480 runs matched stock on their respective backends. The first table shows estimated / sampled peaks in MiB. The second compares mean absolute errors before and after correction, including the two held-out single-image cases. The last table covers Qwen and step 1 only. [Method and limitations](BENCHMARKS.md#fl2va-method)

---

<a id="ram-phases"></a>

## KitchenとSparkのRAM概算（2026-12-24）

**物理RAM使用量（Working Set）** と **プライベートコミット量（Private Bytes）** のピークを別々に推定します。表の単位はMiBです。平均絶対誤差は、各実測値と概算値の差を絶対値にして平均したものです。値が小さいほど実測に近くなります。

### 式を固定した後の 4 条件

FL2VA、テキストのみ、864×480、20 ステップ、Spectrum OFF、ディスク優先で測定しました。4 条件ともキットの標準経路を使用し、同じ計算方式の標準ComfyUIと出力がビット単位で一致しました。

| 方式・フレーム数 | 物理RAM概算 | 実測 | Private Bytes概算 | 実測 |
|---|---:|---:|---:|---:|
| Kitchen・5 | 25,363 | 25,357 | 26,924 | 26,769 |
| Kitchen・73 | 25,380 | 25,381 | 27,632 | 27,585 |
| Spark・73（dense） | 25,495 | 25,380 | 27,329 | 27,704 |
| Spark・124（疎Attention） | 25,664 | 25,654 | 28,515 | 28,395 |

平均絶対誤差は物理RAMが **33 MiB**、Private Bytesが **174 MiB**でした。Spark・73 フレームではPrivate Bytesの実測が概算を **375 MiB**上回りました。124 フレームではサンプリング終了後のPrivate Bytesがステップ 2 以降の最大値を約 3 MiB上回りました。全体の誤差には保存・終了処理までの実測を使っています。

### 既存 95 本での再計算

各記録の入力と実行経路を揃え、工程別に計算する前の式と比較しました。係数の調整にも使った記録です。上の 4 条件と分けて読んでください。

| 方式 | 本数 | 物理RAMの平均絶対誤差（従来式 → 工程別） | Private Bytesの平均絶対誤差（従来式 → 工程別） |
|---|---:|---:|---:|
| Kitchen | 29 | 18 → 18 | 180 → 92 |
| Spark | 66 | 153 → 35 | 489 → 74 |
| 全体 | 95 | 112 → **30** | 394 → **79** |

| 工程 | 物理RAMの平均絶対誤差 | Private Bytesの平均絶対誤差 |
|---|---:|---:|
| 生成準備（起動からサンプリング開始まで） | 146 | 308 |
| ステップ 1 | 32 | 117 |
| ステップ 2～20 | 32 | 79 |

- 95 本の全体ピークは両指標ともサンプリング中でした。実測が概算を上回った最大幅は、物理RAMが **351 MiB**、Private Bytesが **729 MiB**です。後者はKitchen・1920×1088・124 フレーム・RAM退避で観測しました。
- モデルの読み込み設定がすべて自動と仮定すると、平均絶対誤差は物理RAMで 51 MiB、Private Bytesで 91 MiBでした。読み込み方式が分からない場合、Plannerは生成準備にRAM優先時の値を表示します。
- このページの他の節や各検証用CSVには、検証当時のRAM概算値を残しています。工程別の値を調べるには[RAMの工程別CSV](ram-phases.csv)を使ってください。

[表示の読み方](GUIDE_JA.md#ram-estimates) · [検証方法と適用範囲](BENCHMARKS.md#ram-validation)

**English** — The four validation cases at 864×480 matched stock ComfyUI bit for bit. Mean absolute errors were 33 MiB for Working Set and 174 MiB for Private Bytes. On 95 archived runs used for calibration, these errors fell from 112 to 30 MiB and from 394 to 79 MiB respectively. Peak usage exceeded the new estimates by up to 351 and 729 MiB. Other sections retain the estimates recorded for those experiments. [Reading the panel](GUIDE_EN.md#ram-estimates) · [Method and data](BENCHMARKS.md#ram-validation)

---

<a id="kitchen-estimates"></a>

## Kitchenの経路別の概算と実測

**2560×1440・124 フレームのキット標準経路**で、生成当時の予測値を保存してから実測しました。Ref2VAの補正後の値は下の「余白で経路が変わる例」に併記しています。以下はすべてMiBで、予測値にはマージンと利用者の余白を含みません。

| ピーク指標 | FL2VA予測 | 実測 | Ref2VA予測 | 実測 |
|---|---:|---:|---:|---:|
| 専用VRAM | 13,780 | 12,882 | 14,567 | 13,744 |
| 物理RAM（Working Set） | 25,628 | 25,620 | 26,273 | 26,266 |
| プライベートコミット量（Private Bytes） | 39,331 | 38,962 | 40,840 | 40,466 |

標準Kitchenは量子化したQ/K/Vを渡すと、元のBF16領域を解放してから出力を確保します。Plannerはその順番に沿って、同時に必要な量が最大になる時点を見積もります。分割経路の基準値に含まれる共通領域の二重計上も避けています。上の 2 本ではVRAM予測は実測より約 898 MiB、823 MiB高い結果でした。

物理RAMとPrivate BytesはWindowsでComfyUIを新しく起動したときの実測に基づく概算です。Ref2VAではキュー投入後、重複を除いた参照入力の容量を両方に反映します。測定範囲内でモデルの容量が分かるときは、その差も補正します。1920×1088 のFL2VA・RAM退避では、生成当時の式がPrivate Bytesを約 923 MiB低く見積もりました。[工程別の式](#ram-phases) で同じ記録を再計算した誤差は約 −729 MiBです。

### 余白で経路が変わる例

生成当時の予測に既定の余白 2,048 MiBと推定マージン 512 MiBを加えると、標準経路の必要量はFL2VAが 16,340 MiB、Ref2VAが 17,127 MiBでした。

[参照素材を反映した式](#ref2va-inputs)でこのRef2VAの記録を再計算すると、専用VRAMは 13,830 MiB、余白とマージンを加えた必要量は **16,390 MiB**です。検証機で取得した総容量 16,375 MiBを 15 MiB上回るため、既定の余白では引き続きGPU内分割を選びます。

Ref2VAの標準経路を測るため、余白を 1,024 MiBに設定しました。ステップ 1 直前の追加必要量は 13,101 MiBで、空きが 13,085 MiBと 13,082 MiBの 2 回は生成を停止しました。空きが 13,193 MiBまで増えたときは、マージンに食い込む警告が出て完走しました。余白を減らしても、実際に使えるVRAMが増えるわけではありません。

[Kitchenの比較CSV](kitchen-routes.csv)には、2 モデル × 2 解像度の各条件で標準ComfyUIと本キットの 3 経路を掲載しています。各経路の実測は 1 回です。予測欄の`pre-run`は事前予測、`replay`は当時の実行経路に揃えて現在の式で再計算した値です。対照の`comfyui`はPlannerを通さないので予測欄が空です。[出力の一致範囲と各経路の実測](BENCHMARKS.md#kitchen-routes)

**English** — The two 2560×1440 standard Kitchen runs used estimates saved before generation. Dedicated VRAM estimates exceeded measurements by 898 and 823 MiB. The CSV labels these estimates `pre-run` and recalculations from earlier runs `replay`. Ref2VA used 1,024 MiB headroom to exercise standard attention. The default 2,048 MiB selects GPU split here. Two attempts stopped at the live VRAM check before the successful run. RAM estimates are approximate and can be low.

---

<a id="spark-phases"></a>
## Sparkの解像度・尺とVRAMの関係（2026-12-24）

### 同じ解像度で尺を延ばしたら、どの経路になるか

**124fの 2 列は標準経路の概算と実測、362fの 3 列はGPU容量を変えた試算**です。数値はComfyUIプロセスの専用VRAMピーク（MiB）。FL2VA、テキストのみ 384 トークン、20 ステップ、Spectrum OFFで比較しました。動画の長さは124fが約 5.2 秒、362fが約 15.1 秒です。

| 出力 | 124f標準の概算 | 124f標準の実測 | 362f・8 GiB | 362f・12 GiB | 362f・16 GiB |
|---|---:|---:|---:|---:|---:|
| 864×480 | 3,712 | 3,645 | 標準 4,709 | 標準 4,709 | 標準 4,709 |
| 1024×576 | 3,712 | 3,608 | GPU内分割 3,830 | 標準 5,982 | 標準 5,982 |
| 1376×768 | 4,303 | 4,191 | GPU内分割 5,544 | 標準 9,466 | 標準 9,466 |
| 1920×1088 | 6,900 | 6,839 | 予算超過 | GPU内分割 9,389 | GPU内分割 9,389 |
| 2560×1440 | 11,074 | 10,991 | 予算超過 | 予算超過 | RAM退避 11,535 |

Plannerは標準 → GPU内分割 → RAM退避の順で、予算に収まる最初の経路を選びます。たとえば 1920×1088・362fでは標準の概算が 17,627 MiBです。16 GiBのGPUで既定の余白とマージンを引くと使えるのは 13,824 MiBなので、GPU内分割に切り替わります。2560×1440・362fではGPU内分割も 15,501 MiBとなり、RAM退避を選びます。

[容量別の試算 30 件](spark-budgets.csv) には124fの経路候補も収録しました。8 GiBで 2560×1440・124fのRAM退避は概算 5,632 MiBで、余白とマージンを除いた予算と同じです。**8 GiB・12 GiBでの完走は未確認**です。空きVRAMの不足や参照入力によって判定は変わります。

### 実測済み 54 件を同じ経路で再計算した精度

計測時に使った経路に固定し、概算とプロセスのピークを比較しました。標準 23 件、GPU内分割 13 件、RAM退避 18 件です。以下は複数のモデル、参照条件、尺、Spectrumの設定を含む集計です。解像度だけを変えた比較ではありません。最小の差は、概算から実測を引いた最小値です。単位はMiBです。

| 出力 | 件数 | 絶対誤差の中央値 | 平均絶対誤差 | 最小の差 |
|---|---:|---:|---:|---:|
| 864×480 | 20 | 290 | 304 | +67.46 |
| 1024×576 | 1 | 104 | 104 | +104.22 |
| 1376×768 | 7 | 195 | 195 | +97.89 |
| 1920×1088 | 14 | 227 | 1,160 | +60.87 |
| 2560×1440 | 12 | 105 | 104 | +32.04 |

54 件全体の絶対誤差の中央値は **431 → 195 MiB**、平均は **600 → 464 MiB**でした。特に低行数の補正を適用した 17 件では平均が 566 → 253 MiBに下がりました。2560×1440 では保存時の余裕を増やした影響で、平均は 99 → 104 MiBに増えました。最も差が大きいのは、参照入力の作業領域を再利用できるか事前に確定できなかった 1920×1088 の記録で、7,934 MiBの過大評価でした。**54 件には式の調整に使った記録も含みます。**

### 出力を照合した 6 条件

**同じ入力の標準ComfyUIと、20 ステップの出力、全フレーム、音声PCMが 6 条件ともbit一致**しました。単位はMiB。Plannerはいずれも標準経路を選択しました。左の標準ComfyUIと右のPlannerでは、Qwenのメモリ管理などが異なります。概算の対象は右のPlannerです。

| モデル | 出力 | フレーム | 標準ComfyUI実測 | Planner概算 | Planner実測 | 概算 − 実測 |
|---|---:|---:|---:|---:|---:|---:|
| FL2VA | 864×480 | 5 | 14,439 | 3,712 | 3,474 | +238.23 |
| FL2VA | 864×480 | 192 | 14,432 | 3,712 | 3,544 | +168.23 |
| FL2VA | 448×256 | 362 | 14,444 | 3,712 | 3,128 | +584.23 |
| FL2VA | 224×224 | 1,790 | 14,433 | 3,834 | 3,703 | +130.52 |
| FL2VA | 224×224 | 3,592 | 14,457 | 6,048 | 5,936 | +112.5 |
| Ref2VA | 864×480 | 124 | 13,963 | 4,160 | 3,770 | +390.21 |

- 864×480・192fは映像の復号・保存（3,544 MiB）、Ref2VAはQwen（3,770 MiB）、224×224・3,592fはステップ 2 以降（5,936 MiB）でピークを迎えました。3,592fでは音声復号が 4,802 MiBと映像保存の 3,096 MiBを上回りました。
- 物理RAM使用量（Working Set）は 6 件中 4 件で当時の概算を上回り、最大の差はRef2VAの 187 MiBでした。Private Bytesは 6 件とも概算内でした。
- [工程別の概算、実測、出力ハッシュ](spark-phases.csv) · [検証方法と適用範囲](BENCHMARKS.md#spark-phases)

**English** — The first table pairs measured 124-frame runs with simulated route choices at 362 frames. The [budget CSV](spark-budgets.csv) lists all three route estimates in MiB. The second table groups 54 historical runs by resolution, including calibration data. Median absolute error fell from 431 to 195 MiB overall. The last table covers six separate comparisons. All matched stock ComfyUI bit for bit. See [phase measurements](spark-phases.csv) and [test conditions](BENCHMARKS.md#spark-phases).

---

<a id="kitchen-small"></a>
## Kitchenの低解像度での概算と実測（2026-12-24）

**5 モデル、7 条件で、生成全体の専用VRAMピークの平均絶対誤差が 1,279.1 MiBから 290.4 MiBに縮まりました（77.3% 改善）。** 全件でPlannerは標準経路を選び、同じ重みと入力を使った標準ComfyUIのKitchenと出力が一致しました。

単位はMiB。変更前の式を同じ入力・経路で再計算し、現行の概算と同じ実測値に対して比較しました。差は「現行概算 − 実測」で、正の値は高めの見積もりです。表は整数に丸め、集計には丸める前の値を使いました。

| モデル | 出力 | 合計行数 | 変更前 | 現行概算 | 実測 | 差 |
|---|---|---:|---:|---:|---:|---:|
| FL2VA | 864×480 | 15,783 | 4,574 | 3,584 | 3,570 | +14 |
| PinkCherry v1.8 Hybrid | 864×480 | 15,783 | 4,574 | 3,584 | 3,570 | +14 |
| Ref2VA | 864×480 | 25,215 | 5,187 | 4,256 | 3,608 | +648 |
| DaSiWa V5XS | 864×480 | 25,215 | 5,187 | 4,256 | 3,866 | +390 |
| PRISM INT8 | 864×480 | 25,215 | 5,187 | 4,256 | 3,802 | +454 |
| PinkCherry v1.8 Hybrid | 672×384 | 10,122 | 4,451 | 3,488 | 3,346 | +142 |
| PRISM INT8 | 1152×640 | 36,870 | 5,945 | 4,760 | 4,390 | +370 |

- **ピークの位置**　864×480 のFL2VAとPinkCherryでは動画の保存時、同寸法のRef2VA系ではサンプリング前、1152×640 のPRISMではステップ 2 以降でした。サンプリングだけを見ても、生成全体のピークは分かりません。
- **余白**　最小差は 14.23 MiBでした。約 100 msごとの測定では短いピークを取りこぼす可能性があります。表には推定マージン 512 MiBと利用者の余白 2,048 MiBを含めていません。実行直前の空き確認も引き続き行います。
- **RAM**　このVRAM補正の検証時点では、同一経路の物理RAM（Working Set）とプライベートコミット量（Private Bytes）の概算は、7 条件とも変更前と同じです。PinkCherryでは物理RAMの実測が概算を約 84～86 MiB上回りました。
- **適用範囲**　Kitchenで`cudaMallocAsync`を確認でき、合計 43,126 行未満のときに適用します。ステップ 2 以降の基本式には 15,783 行の下限を設け、小さい入力を際限なく外挿しません。43,126 行以上のKitchenにはこの補正を使いません。[Sparkの適用条件](BENCHMARKS.md#spark-phases) は別に定めています。

[測定方法・出力の照合範囲](BENCHMARKS.md#kitchen-small) · [工程別の実測、RAM、出力ハッシュを含むCSV](kitchen-small.csv)

**English** — From left to right, the table gives checkpoint, dimensions, packed rows, previous estimate, current estimate, measured peak and current estimate minus peak in MiB. Across seven standard-route runs, mean absolute error fell by 77.3%. The smallest observed gap was 14.23 MiB before headroom and the safety margin. This measures prediction accuracy. Actual peaks can vary between runs. This adjustment applies only to Kitchen below 43,126 rows. [Spark has separate rules](BENCHMARKS.md#spark-phases).

---

<a id="prism"></a>
## Singularity × 10Eros Max PRISM INT8の実測

Ref2VAに画像 9 枚と動画 3 本を入力し、20 ステップ、Spectrum OFFで各条件を 1 回ずつ測定しました。メモリはComfyUIプロセスのピーク、生成時間はキュー投入から保存完了までです。標準ComfyUIとの一致は同じ方式・同じ出力サイズの組ごとに確認しました。

| 出力 | 方式 | 実行経路 | 専用VRAM | 物理RAM | Private Bytes | 生成時間 | 標準との比較 |
|---|---|---|---:|---:|---:|---:|---|
| 864×480・124f | Kitchen | 標準ComfyUI | 14,070 MiB | 16.87 GiB | 30.81 GiB | 4分15秒 | 比較元 |
| 864×480・124f | Kitchen | Planner・標準 | 3,570 MiB | 24.78 GiB | 28.30 GiB | 4分37秒 | bit一致 |
| 864×480・124f | Kitchen | Planner・GPU内分割 | 3,570 MiB | 24.90 GiB | 27.29 GiB | 6分56秒 | bit一致 |
| 864×480・124f | Kitchen | Planner・RAM退避 | 3,570 MiB | 25.24 GiB | 27.45 GiB | 8分29秒 | bit一致 |
| 864×480・124f | Spark | 標準ComfyUI | 14,264 MiB | 16.95 GiB | 31.09 GiB | 4分02秒 | 比較元 |
| 864×480・124f | Spark | Planner・標準 | 3,738 MiB | 25.02 GiB | 28.37 GiB | 4分19秒 | bit一致 |
| 864×480・124f | Spark | Planner・GPU内分割 | 3,878 MiB | 25.03 GiB | 27.60 GiB | 6分04秒 | bit一致 |
| 864×480・124f | Spark | Planner・RAM退避 | 3,674 MiB | 25.28 GiB | 27.35 GiB | 7分29秒 | bit一致 |
| 1920×1088・362f | Kitchen | Planner・GPU内分割 | 9,495 MiB | 25.28 GiB | 34.97 GiB | 2時間29分09秒 | 完走・未比較 |

### PRISMでのKitchenの工程別ピーク

**生成全体の専用VRAMは 3 経路とも標準ComfyUI比で 74.6% 減りました。** サンプリング中だけを見ると、Plannerの標準経路に比べてGPU内分割で約 1,176 MiB、RAM退避で約 1,375 MiB減りました。生成全体のピークはどの経路もサンプリング後にあり、この条件では標準経路が最短時間で完走しました。

| Plannerの経路 | サンプリング前 | サンプリング中 | サンプリング後 | サンプリング中の概算 | サンプリング時間 |
|---|---:|---:|---:|---:|---:|
| 標準 | 3,514 MiB | 3,398 MiB | 3,570 MiB | 5,187 MiB | 232.41 秒 |
| GPU内分割 | 3,354 MiB | 2,222 MiB | 3,570 MiB | 3,962 MiB | 363.28 秒 |
| RAM退避 | 3,546 MiB | 2,023 MiB | 3,570 MiB | 3,617 MiB | 462.07 秒 |

- **測定時期**　この経路比較は低解像度向けの概算を導入する前に行いました。表と`prism.csv`には当時の概算を残しています。
- **VRAMの概算**　当時は 25,215 行の入力に対してステップ 2 以降を最低 43,126 行として計算し、全体のピークを標準経路で 5,187 MiB、GPU内分割とRAM退避で 4,320 MiBと見積もりました。[別途行った標準経路の再測定](#kitchen-small)では現行概算が 4,256 MiB、実測が 3,802 MiBでした。
- **検証当時のRAM概算**　モデル容量の差に応じて、PRISMでは基準値から 652 MiBを引きました。物理RAMの概算は標準経路で実測より約 5 MiB、RAM退避で約 13 MiB高く、RAM退避のPrivate Bytesは実測の方が約 145 MiB多くなりました。
- **固定RAM**　RAM退避で確保した 361,482,240 バイト（344.74 MiB）は処理後に解放されました。
- **長尺試験**　1920×1088・362 フレームでは既定の余白 2,048 MiBでGPU内分割を使用しました。専用VRAMの概算 10,164 MiBは実測より約 669 MiB高く、Private Bytesは実測の方が約 609 MiB多くなりました。

### PRISMでのSparkの工程別ピーク

**サンプリング中の専用VRAMは、GPU内分割で 822 MiB、RAM退避で約 1,077 MiB減りました。** 比較元はPlannerの標準経路です。生成全体で見ると、GPU内分割はサンプリング前にピークを迎え、標準経路より 140 MiB多く使いました。RAM退避のピークはサンプリング後で、標準経路より 64 MiB少なくなりました。

| Plannerの経路 | サンプリング前 | サンプリング中 | サンプリング後 | サンプリング中の概算 | サンプリング時間 |
|---|---:|---:|---:|---:|---:|
| 標準 | 3,738 MiB | 3,180 MiB | 3,608 MiB | 3,617 MiB | 217.02 秒 |
| GPU内分割 | 3,878 MiB | 2,358 MiB | 3,674 MiB | 2,507 MiB | 314.41 秒 |
| RAM退避 | 3,494 MiB | 2,103 MiB | 3,674 MiB | 2,248 MiB | 405.91 秒 |

- **自動選択**　測定当時の概算は 3 経路とも 4,320 MiBでした。[現在の式](#spark-phases)で再計算すると、生成全体は 3 経路とも 4,160 MiB、サンプリング中は表の上から順に 3,362、2,507、2,248 MiBです。既定の余白 2,048 MiBで自動選択された標準経路が、この試験では最速でした。残りの 2 経路は検証時のみ候補を絞って測定しました。
- **固定RAM**　RAM退避では 25,215 行 × 3 グループ × 14 ヘッド × 128 要素 × 2 バイトの計 271,111,680 バイト（258.55 MiB）を登録し、終了時に解放を確認しました。固定領域のサイズと、ComfyUIプロセス全体の物理RAMのピーク差は別の指標です。
- **計測条件**　約 0.1 秒間隔で記録しました。Sparkの 4 本すべてで、ComfyUIは参照動画用のバッファを一括確保できず、分割読み込みに切り替えました。参照入力は一致し、指定したAttention経路で完走しました。

**English** — At 864×480, peak dedicated VRAM fell by 74.6% across all three Kitchen routes and 73.8% with standard Spark relative to their respective stock runs. Kitchen sampling peaked at 3,398, 2,222 and 2,023 MiB for standard, GPU split and RAM offload. All three peaked at 3,570 MiB after sampling. Both Kitchen and Spark estimates in this comparison reflect the formulas used at measurement time. A [separate PRISM run](#kitchen-small) on the standard route measured 3,802 MiB against the current estimate of 4,256 MiB. The RAM estimate also accounts for checkpoint size. Planner selected the standard route automatically for both backends. Compared with Planner's standard Spark, GPU splitting and RAM offload saved 822 and 1,077 MiB during sampling. Overall peaks changed by +140 and −64 MiB because they occurred outside sampling. RAM offload registered and released 258.55 MiB of pinned RAM. All four Spark runs loaded reference frames in chunks. We measured each configuration once. The longer PRISM Kitchen run at 1920×1088 had no stock comparison.

[照合範囲 / Parity checks](BENCHMARKS.md#prism) · [実測値と生成時の予測 / Measurements and pre-run estimates (CSV)](prism.csv)

---

<a id="stream"></a>
## 1. Ref2VA · 1920×1088 · 362フレーム · 2K参照動画の逐次読み込み

- **計測日・構成:** 2026-12-20 / ComfyUI 0.49.0 / Spark HG4（RAM退避）/ Spectrum OFF / `res_multistep` 20 step / seed `1261027102026` / 外部音声ガイドなし（`--use-ck-attention`有効）
- **入力素材:** 静止画 **9 枚** ＋ **2560×1440・24 fps・362 フレームの動画 2〜3 本**（3 本目は 124 フレーム素材を繰り返して 362 フレームにした負荷試験用。各動画を映像VAEで 362 フレーム、Qwenで 31 枚処理）
- **参照幅の自動選択:** 手動上限は両方 `0`。通常の内部寸法 `1344×768` から、`auto_reference_width`によりVRAM予算（総VRAM 16,375 MiB − 余白 2,048 MiB − 誤差マージン 512 MiB）に収まる共通幅を自動選択しました。

### 実行時間と内部トークン・行数

| 参照動画本数 | 自動選択された内部サイズ／本 | Qwenトークン数 | 全行数 | Sampling (秒) | 全体時間 |
|---|---|---:|---:|---:|---:|
| **2 本** | 992×544 | 21,300 | 357,209 | 16,442.20 | 4:42:03 |
| **3 本** | 800×448 | 21,381 | 356,862 | 16,889.89 | 4:50:53 |

### Planner予測値と実測ピーク（マージン 512 MiB加算前の予測値）

| 参照動画本数 | 専用VRAM予測 / 実測 (MiB) | 物理RAM使用量（ピーク） 予測 / 実測 (MiB) | プライベートコミット量（ピーク） 予測 / 実測 (MiB) | GPU全体の最小空きVRAM (MiB) |
|---|---:|---:|---:|---:|
| **2 本** | 13,568 / **11,554** | 30,562 / **30,449** | 37,952 / **37,816** | 3,073 |
| **3 本** | 13,600 / **13,378** | 30,560 / **30,427** | 37,942 / **37,585** | **1,112** |

- **観測詳細:** ピークは両方ともサンプリング開始前に発生しました。step 1直前の空き確認はいずれも警告付き続行（必要量を引いた残りが 1,451 / 1,360 MiBで設定余白 2,048 MiBを下回ったため）となりました。Spark 1,000 回実行、退避領域の解放、Qwen作業領域の再利用（50/50）を確認し、参照latent・タグ・Qwen出力は同一内部寸法での事前エンコード試験と**bit一致**しました（純正Spark標準経路との完成動画比較は未実施）。
- **停止時の再試行候補**　2560×1440・362 フレームの実行記録から、VRAMが 32 / 10 / 22 MiB不足して停止した 3 件と、完走した 3 件をCPU上で照合しました。提案された参照幅（896 → 864、640 → 608、512 → 480 px）は、対応する完走例の幅と一致しました。提案表示から再実行までの一連の操作はGPUでは未検証です。[参照幅の調整方法](GUIDE_JA.md#stream)

---

<a id="qhd-362f"></a>
## 2. Sparkでの 2560×1440 · 362 フレーム（約 15.08 秒）の生成

同じ解像度と尺での[Kitchenの完走結果](#kitchen-full)も掲載しています。

Spectrum OFF、Plannerが自動選択した**Spark 4分割＋RAM退避経路**での結果です（FL2VAはテキストのみ、Ref2VAは 864×480 画像 9 枚＋256×144・56f動画 3 本を参照）。

| モデル | ComfyUI版 | 専用VRAM (MiB) | プライベートコミット量（ピーク） (MiB) | 物理RAM使用量（ピーク） (MiB) | Sampling (秒) | 全体時間 |
|---|---|---:|---:|---:|---:|---:|
| **FL2VA** | 0.49.0 | 11,503 | 38,049 | 30,148 | 7,798.3 | 2:13:18 |
| **Ref2VA** | 0.49.0 | 11,735 | 38,974 | 30,877 | 9,052.4 | 2:34:39 |
| **FL2VA** | 0.48.0（必要量を指定してRAMを確保） | 11,487 | 38,072 | 30,042 | 8,019.7 | 2:17:09 |
| **FL2VA** | 0.48.0（比較用、CSVの`spark-host-legacy`） | 11,583 | 42,224 | 30,202 | 7,950.1 | 2:15:50 |

- **FL2VAの出力比較**　ComfyUI 0.49.0と 0.48.0 で退避用RAMの必要量を指定して生成したところ、入力ノイズ、最終映像・音声latent、全 362 フレーム、MP4の映像・音声データと復号結果が一致しました。埋め込みメタデータの長さには 176 バイトの差がありました。0.48.0 で退避方式だけを変えた 2 件では、MP4ファイル全体が一致しました。
- **Ref2VAの比較範囲**　同じ素材を使った 1920×1088・124 フレームの記録と、参照入力とテキスト条件のハッシュを照合しました。362 フレームでは標準Sparkの見積もりが検証機のVRAM容量を超えたため、標準経路と完成動画を比較していません。

### Planner予測値と実測ピーク（ComfyUI 0.49.0・安全マージン加算前）

| モデル | 専用VRAM予測 → 実測 (MiB) | プライベートコミット量（ピーク） 予測 → 実測 (MiB) | 物理RAM使用量（ピーク） 予測 → 実測 (MiB) | RAM退避バッファ確保量 |
|---|---:|---:|---:|---:|
| **FL2VA** | 11,535 → 11,503 | 38,421 → 38,049 | 30,341 → 30,148 | 約 3.87 GiB |
| **Ref2VA** | 11,789 → 11,735 | 38,694 → 38,974 | 30,570 → 30,877 | 約 3.97 GiB |

> Ref2VAのstep 1単体では予測 11,296 MiBに対し 11,351 MiBを観測し（全体ピークはstep 2以降）、プライベートコミット量（ピーク）と物理RAM使用量（ピーク） も予測を約 280〜307 MiB上回りました。常に余白を残して運用してください。

### 参考：画像バッチ方式（`H3ReferencePack`）で高解像度の動画を使う場合の負荷

画像バッチ方式（`h3_ref2va_video_ui.json`）では、Plannerが動く前にComfyUIが動画全フレームをRGB `float32`配列としてRAMに展開します。

| 参照素材の構成（出力はいずれも 2560×1440・362f） | 読み込み時のRGB配列 | モデル処理の全行数 | 16 GB設定での結果 |
|---|---:|---:|---|
| 864×480 画像 9 枚 ＋ 256×144・56f動画 3 本 | **113.6 MiB** | 396,222 | **生成完走**（VAE常駐ページ 16→0 解放、Qwen後 704 MiB解放） |
| 2560×1440 画像 9 枚 ＋ 2560×1440・362f動画 3 本 | **45.1 GiB**（動画1本約 14.9 GiB） | 824,094 | 入力形状からの試算のみ（**16 GB予算で`NO_FIT`**） |

長尺・高解像度の動画を参照する場合は、必ず [逐次読み込み方式（第1節）](#stream) を使用するか、事前に必要な区間・解像度へ切り出してください。

---

<a id="fl2va-124f"></a>
## 3. FL2VA · 124フレーム（約 5.17 秒）4 解像度 × 8 設定の比較

ComfyUI 0.49.0、テキスト入力のみ（画像・動画・音声・追加LoRAなし、`--use-ck-attention`なし）で各解像度 8 通りを計測しました。`Spark標準` は本キットの周辺メモリ最適化を有効にしたままAttentionに標準Sparkを使う経路です（分割・退避の計測時は試験用に上位候補を除外して強制選択）。

- **出力一致範囲:** 同一解像度・同一Spectrum設定における`Spark標準`vs `Spark GPU分割` / `Spark RAM退避` の全 16 組で、**全 20 step・最終latent・保存前全フレーム・PCM・MP4ファイル全体がbit一致**しました。また`Spark標準` と`Kitchen`はComfyUI 0.48.0の同設定 16 組と全フレーム・復号音声・MP4映像音声データが一致しました。
- **Spectrum ONの挙動:** Spark分割・退避経路では 20 step中 11 回で実計算、9 回で予測を使用しました（Spectrum ON/OFF間、およびSpark/Kitchen間は出力が変わります）。

### 2560×1440（124フレーム）

| 経路 | Spectrum | 専用VRAM (MiB) | プライベートコミット量（ピーク） (MiB) | 物理RAM使用量（ピーク） (MiB) | Sampling (秒) | 全体時間 |
|---|:---:|---:|---:|---:|---:|---:|
| Spark標準 | OFF | 10,991 | 37,130 | 25,687 | 1,141.6 | 0:20:23 |
| Spark標準 | ON | 11,239 | 44,112 | 32,500 | 668.5 | 0:12:30 |
| Spark GPU分割 | OFF | 6,183 | 32,327 | 25,693 | 1,237.4 | 0:22:29 |
| Spark GPU分割 | ON | 6,343 | 39,206 | 32,508 | 726.6 | 0:13:28 |
| Spark RAM退避 | OFF | 5,597 | 30,963 | 27,065 | 1,640.3 | 0:28:38 |
| Spark RAM退避 | ON | 5,629 | 37,862 | 33,882 | 954.2 | 0:17:17 |
| Kitchen | OFF | 5,399 | 32,160 | 27,380 | 3,625.5 | 1:01:43 |
| Kitchen | ON | 5,431 | 38,773 | 34,205 | 2,036.0 | 0:35:15 |

### 1920×1088（124フレーム）

| 経路 | Spectrum | 専用VRAM (MiB) | プライベートコミット量（ピーク） (MiB) | 物理RAM使用量（ピーク） (MiB) | Sampling (秒) | 全体時間 |
|---|:---:|---:|---:|---:|---:|---:|
| Spark標準 | OFF | 6,839 | 32,774 | 25,575 | 501.7 | 0:09:14 |
| Spark標準 | ON | 6,919 | 36,748 | 29,448 | 310.5 | 0:06:03 |
| Spark GPU分割 | OFF | 4,477 | 30,065 | 25,584 | 567.0 | 0:10:19 |
| Spark GPU分割 | ON | 4,573 | 34,006 | 29,450 | 339.8 | 0:06:31 |
| Spark RAM退避 | OFF | 4,509 | 29,269 | 26,365 | 840.1 | 0:14:54 |
| Spark RAM退避 | ON | 4,573 | 33,213 | 30,233 | 481.2 | 0:08:53 |
| Kitchen | OFF | 4,311 | 29,777 | 26,483 | 1,472.7 | 0:25:24 |
| Kitchen | ON | 4,407 | 33,662 | 30,360 | 846.2 | 0:14:57 |

### 1376×768（124フレーム）

| 経路 | Spectrum | 専用VRAM (MiB) | プライベートコミット量（ピーク） (MiB) | 物理RAM使用量（ピーク） (MiB) | Sampling (秒) | 全体時間 |
|---|:---:|---:|---:|---:|---:|---:|
| Spark標準 | OFF | 4,191 | 30,001 | 25,506 | 215.1 | 0:04:11 |
| Spark標準 | ON | 4,199 | 32,023 | 27,470 | 137.7 | 0:02:52 |
| Spark GPU分割 | OFF | 3,869 | 28,642 | 25,511 | 275.4 | 0:05:10 |
| Spark GPU分割 | ON | 3,901 | 30,681 | 27,475 | 169.1 | 0:03:24 |
| Spark RAM退避 | OFF | 3,869 | 28,300 | 25,911 | 416.5 | 0:07:30 |
| Spark RAM退避 | ON | 3,901 | 30,300 | 27,874 | 246.2 | 0:04:39 |
| Kitchen | OFF | 3,767 | 28,409 | 25,904 | 579.7 | 0:10:15 |
| Kitchen | ON | 3,895 | 30,548 | 27,875 | 342.2 | 0:06:16 |

### 864×480（124フレーム）

| 経路 | Spectrum | 専用VRAM (MiB) | プライベートコミット量（ピーク） (MiB) | 物理RAM使用量（ピーク） (MiB) | Sampling (秒) | 全体時間 |
|---|:---:|---:|---:|---:|---:|---:|
| Spark標準 | OFF | 3,645 | 28,225 | 25,456 | 141.4 | 0:03:16 |
| Spark標準 | ON | 3,677 | 29,185 | 26,238 | 69.2 | 0:01:35 |
| Spark GPU分割 | OFF | 3,613 | 27,737 | 25,467 | 155.0 | 0:03:01 |
| Spark GPU分割 | ON | 3,677 | 28,783 | 26,242 | 97.2 | 0:02:01 |
| Spark RAM退避 | OFF | 3,613 | 27,628 | 25,629 | 219.4 | 0:04:04 |
| Spark RAM退避 | ON | 3,645 | 28,578 | 26,398 | 128.9 | 0:02:33 |
| Kitchen | OFF | 3,607 | 27,673 | 25,541 | 231.4 | 0:04:17 |
| Kitchen | ON | 3,575 | 28,577 | 26,323 | 135.2 | 0:02:41 |

---

<a id="csv-guide"></a>
## 4. `benchmarks.csv`（全 46 行）のカラム定義

[benchmarks.csv](benchmarks.csv)にはFL2VA 35 本・Ref2VA 11 本の全 46 計測レコードを収録しています（入力素材および生成MP4本体は同梱していません）。

| カラム名 | 単位・内容 | 主な値の意味 |
|---|---|---|
| `model` | モデル種別 | `FL2VA`（35行） / `Ref2VA`（11行） |
| `width`, `height`, `frames`, `steps` | 出力寸法・尺・ステップ | ピクセル幅・高さ、フレーム数（124 または 362）、ステップ数（20） |
| `comfyui` | ComfyUIバージョン | `0.49.0` または比較用の `0.48.0` |
| `route` | Attention実行経路 | `spark-stock`（キット環境＋標準Spark）、`spark-gpu`（GPU内4分割）、`spark-host` / `spark-host-exact` / `spark-host-legacy`（RAM退避）、`kitchen`、`*-reference` vs `*-optimized`（Ref2VA Stock vs Kit比較） |
| `spectrum` | Spectrum設定 | `OFF` / `ON` |
| `total_s`, `sampling_s` | 所要時間（秒） | ジョブ全体時間（秒）、サンプリング区間時間（秒） |
| `process_vram_mib`, `private_mib`, `working_set_mib` | メモリピーク（MiB） | 順に専用VRAM、プライベートコミット量（ピーク）、物理RAM使用量（ピーク）。3 列は加算不可 |
| `comparison` | 出力一致の照合種別 | `spark-stock-same-spectrum`（同Spectrum標準Sparkとbit一致）、`previous-0.48.0-media` / `0.48.0-exact-vs-0.49.0`（0.48.0と映像・音声一致）、`host-vs-host`（退避方式間一致）、`reference-vs-kit`（StockとPCM/全フレーム一致）、`reference-encode-2clips` / `3clips`（事前参照エンコードとbit一致）、`completed-no-stock`（完走確認のみ・標準比較なし） |
| `mp4_sha256` | ファイル全体のSHA-256 | MP4コンテナ全体のハッシュ（映像・音声が同一でも埋め込みメタデータ差で変化します） |

---

<a id="english-summary"></a>
## English Summary

[Long Kitchen clips](#kitchen-long) cover three full 362-frame comparisons. [FL2VA with audio](#audio-guide) covers four full comparisons and two first-step measurements. [FL2VA with frame inputs](#fl2va-frames) covers four full runs and three first-step measurements. [RAM estimates by phase](#ram-phases) cover 95 replays and four validation cases. [Spark estimates by resolution](#spark-phases) include six output comparisons and simulated budgets. [Small-input Kitchen estimates](#kitchen-small) cover seven cases across five checkpoints. [PRISM measurements](#prism) cover nine additional runs. See the [separate CSV](prism.csv) for peak memory, elapsed time and the media payload hashes.

These 46 measurements describe memory use, runtime and estimate accuracy. Kitchen runs used a different execution environment from the [eight stock comparisons](BENCHMARKS.md#parity). The CSV hashes identify the files produced in each run.

- **Overview:** [benchmarks.csv](benchmarks.csv) records 46 single-run observations on Windows x64 with an RTX 4070 Ti SUPER 16 GB (35 FL2VA runs + 11 Ref2VA runs) at 24 fps and 20 steps. Memory columns report ComfyUI process peaks in MiB sampled every ~0.1 s (`process_vram_mib`, `private_mib`, `working_set_mib`—distinct metrics, never summed). Ref2VA runs used `--use-ck-attention`; FL2VA runs omitted it. `private_mib` measures peak private commit (Private Bytes) and `working_set_mib` measures peak physical RAM usage (Working Set).
- **Section 1 (`#stream` — Streaming 2560×1440 References):** Tested 1920×1088, 362-frame outputs using nine images plus two or three 2560×1440, 362-frame video clips (clip 3 uses a 124-frame source repeated to 362 frames for load testing) with Spark HG4 host offload and `auto_reference_width=True`. Auto sizing chose `992×544` (2 clips, peak 11,554 MiB VRAM, min GPU-wide free 3,073 MiB) and `800×448` (3 clips, predicted 13,600 MiB vs. observed 13,378 MiB, min GPU-wide free 1,112 MiB). Reference latents, tags, and Qwen outputs matched standalone encoder checks bit for bit. Step-1 `video_width_limit` retry advice was added afterward and validated on CPU against 6 recorded 2560×1440 362f memory traces.
- **Section 2 (2560×1440 · 362 Frames):** Both FL2VA (text) and Ref2VA (9 images + three 256×144 56f clips) completed ~15.08 s outputs with audio via Spark host offload in 11,503–11,735 MiB of dedicated process VRAM and 30,148–30,877 MiB of peak physical RAM usage. By contrast, feeding three full 2560×1440 362f clips into the legacy frame-batch Ref2VA workflow expands ~45.1 GiB of float32 RGB arrays in RAM before planning and fails 16 GB budget checks (`NO_FIT`).
- **Section 3 (FL2VA · 124 Frames):** Across 16 pairs comparing `spark-stock` against `spark-gpu` and `spark-host` at matching resolutions and Spectrum settings, all 20 steps, latents, frames, PCM, and entire MP4 files matched bit for bit. For 124-frame paired Ref2VA comparisons against stock ComfyUI, see [BENCHMARKS.md](BENCHMARKS.md).
