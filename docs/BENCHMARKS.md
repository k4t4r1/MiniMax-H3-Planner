# 標準経路（Stock）との比較検証レポート

[トップ（README）](../README.md) · [ユーザーガイド](GUIDE_JA.md) · [実測データ総覧](RESULTS.md) · [解像度・参照別 46 件CSV](benchmarks.csv) · [Kitchenの長尺検証](#kitchen-long-method) · [音声ガイド](#audio-guide-method) · [Ref2VAの参照素材](#ref2va-method) · [FL2VAの先頭・末尾画像](#fl2va-method) · [RAMの検証](#ram-validation) · [Sparkの検証](#spark-phases) · [Kitchenの低解像度の検証](#kitchen-small) · [PRISMの追加検証](#prism) · [English Summary](#english-summary)

[標準モデルと派生モデルの 8 組](#parity) では、同じ計算方式を使ったときに標準ComfyUIと出力が一致するかを調べました。[Ref2VAの解像度別比較](#resolution) では、VRAMとRAMの使用量に加えて生成時間と予測誤差を掲載しています。[362 フレームの生成とFL2VAの解像度別測定](RESULTS.md) も参照してください。

---

<a id="kitchen-offload-method"></a>

## KitchenのRAM退避と並行転送

[結果](RESULTS.md#kitchen-offload) · [測定 6 件](kitchen-offload.csv)

RTX 4070 Ti SUPER、Windows、ComfyUI 0.49.0、FL2VA ConvRot INT8、テキストのみ、24 fps、seed 1261027102026、20 ステップ、Spectrum OFF。1920×1088・124fは 384 トークン・余白 10,752 MiB、1536×864・362fは 44 トークン・余白 9,216 MiB、2560×1440・362fは 44 トークン・余白 2,048 MiBです。実行時間はサーバー起動を除き、メモリはComfyUIプロセスの観測最大値を使いました。

**適用条件**　KitchenでRAM退避を選び、固定RAMを使用するCUDAのBF16経路で、28 ヘッド × 2 組、ヘッド幅 128、通常の処理単位が 4,096 行の場合です。Qの処理と転送を最大 2,048 行に分け、転送元の 14 MiBの領域をコピー完了後に再利用します。K/Vは全行を参照し、復元と出力射影は最大 4,096 行のままです。予算の見積もりでは引き続き 4,096 行分を見込みます。

**1920×1088 と 1536×864**　組み込み前の並行転送で全編を生成し、標準Kitchenと順次転送の両方に対して、各ステップのモデル出力とlatent、最終samples、各フレーム、音声PCM、MP4の映像・音声パケットと時刻を照合しました。順次転送と並行転送はMP4全体も一致しました。標準ComfyUIとの比較ではコンテナ全体のハッシュは異なります。

**1536×864 での部分検証**　配布用コードで 1536×864・362fの最初のステップを 2 層目まで実行し、各層でAttentionが 138 回、復元が 35 回、両層の残差が順次転送・並行転送の両方と一致することを確認しました。専用VRAMは最初のAttention開始時に 3,627.5 MiB、2 層目で 4,098.0 MiBと、組み込み前の短い試験より両地点で 32 MiB高い値でした。開始時点の差の原因は未特定です。この試験は 2 層で終了し、全編のピークは測定していません。

**2560×1440・362fでの全編比較**　配布用の並行転送と、変更前の順次転送で同一の入力を使いました。両方とも`res_multistep` / `simple`、`--fast-disk`でRAM退避が自動選択されました。標準Kitchenの概算は 34,816 MiBで、予算 13,815 MiBを超えるため、標準との比較は行っていません。配布用コードでは並行転送が有効で、Attentionは 378,000 回（順次転送は 190,000 回）でした。初期ノイズ、Qwen出力、sigma、映像と音声の各ステップのモデル出力・latent・denoised、最終latent、362 フレーム、音声PCM、映像・音声計 835 パケットの内容と時刻、MP4全体が一致しました。

**計測上の制約**　約 100 ms間隔でRAMと専用VRAMを、並行転送の全条件と 2560×1440 の順次転送では約 10 ms間隔でも専用VRAMを記録しました。2560×1440 の並行転送時は観測間隔が通常計測で最長 3.084 秒、高速計測で最長 0.660 秒まで開いており、瞬間的なピークを取りこぼす可能性があります。CSVの`median_other_max_pct`は、他プロセスのGPUエンジン使用率のうち各時点の最大値を取り、サンプリング区間で中央値を求めたものです。2560×1440 では順次 1.761%、並行 5.218% でした。時間の補正には使っていません。

CSVの`stock_bit_match`は標準Kitchenとのステップ・映像・音声の一致を示し、`not_tested`は標準との比較なしを表します。`mp4_sha256`は各RAM退避方式で保存したファイルのハッシュです。

**English** — The 1920×1088 and 1536×864 tests used the overlap implementation before integration. Both matched stock Kitchen through steps, frames, PCM and timed packets. Only the offload pairs matched as entire MP4 files. A separate two-layer test of the packaged code at 1536×864 matched both residuals but observed 32 MiB more VRAM at both checkpoints.

The full 2560×1440 test compared packaged overlap with sequential offload. Both used 44 tokens and 2,048 MiB of headroom. Stock Kitchen exceeded the budget (`stock_bit_match=not_tested`). All 20 steps, 362 frames, PCM, 835 timed packets and the complete MP4 matched between offload methods. The longest gaps in the overlap run were 3.084 s for the regular memory samples and 0.660 s for the faster VRAM samples. Brief peaks may have been missed. We report raw elapsed times without adjusting for other GPU activity.

<a id="kitchen-transfer-method"></a>

### Kitchenの転送方法と外部負荷の調べ方

[結果とグラフ](RESULTS.md#kitchen-transfer-timing) · [全編のステップ別CSV](kitchen-offload-steps.csv) · [追加試験の層別CSV](kitchen-offload-layers.csv)

**全編の計測**　2560×1440・362 フレームの順次転送と並行転送について、各 20 ステップのモデル呼び出し開始から出力までを比較しました。CSVの`forward_s`はこの区間の秒数です。保存やステップ間の処理は含みません。

約 0.5 秒ごとにWindows PDHで取得したGPUエンジン別の記録から、ComfyUIと同じGPUの`eng_0_3D`を使う他プロセスの使用率を合計しました。各標本が計算区間に重なる時間で加重平均した値が`other_3d_pct`です。コピーや動画エンコードなども対象とする全編CSVの`median_other_max_pct`とは集計方法が違います。

ステップごとの計算時間と`other_3d_pct`のピアソン相関係数は、順次 0.979、並行 0.945 でした。自プロセスの3Dと一部のコピーエンジンには 100% を超える標本がありました。自他の3Dと他プロセスのコピーエンジン 4 が 0〜100%、取得間隔が 0.25〜0.75 秒の標本に絞って単純平均した場合も、順次 0.973、並行 0.944 でした。各 20 点は 1 本の中の連続した記録であり、時間の補正には使っていません。

**層ごとの計測**　同じ入力で 3 回起動し、各回とも最初のステップの 3 層目で止めました。各方式が各層に 1 回ずつ当たるように順番を変えました。比較用の順次転送では、従来方式のQの分割単位だけを半分にしました。全方式でK/Vは全 386,450 行を参照し、復元と出力射影は最大 4,096 行ずつです。1 層のAttention呼び出しはQが 4,096 行なら 190 回、2,048 行なら 378 回です。

`wall_s`は、各層のAttention処理の前後でGPUを同期し、転送・復元・出力射影を含めて測った秒数です。残差のSHA-256計算は時間から除きました。`residual_sha256`は同じ層の 3 方式で比較します。追加試験で完成動画は作成していません。

**English** — For each full run, we compared 20 forward passes with the time-weighted utilization of the same GPU engine by other processes. Pearson correlations were 0.979 for sequential transfers and 0.945 for overlap. Filtering anomalous samples and averaging the remaining samples without weighting gave 0.973 and 0.944. These are consecutive steps from two videos. We did not adjust the timings for background load.

For the short test we rotated three methods across the first three layers in three starts. Each method ran once per layer. We synchronized the GPU before and after each attention call at the layer level, including transfers, restoration and projection but excluding residual hashing. The test stopped after layer 3 of step 1. Its hashes compare residuals within each layer.

<a id="kitchen-long-method"></a>

## Kitchen標準経路のVRAM予測と長尺の照合

[測定結果](RESULTS.md#kitchen-long) · [全体のCSV](kitchen-long.csv) · [60 ステップのCSV](kitchen-long-steps.csv)

**計算方法**　標準経路では、分割経路のピークと標準Attentionの追加分が同時に発生するとは限りません。そこで量子化、出力の並べ替え、射影のうち最も大きい作業領域に、残差、回転位置情報、条件入力、サンプラーが保持するデータを加えて見積もります。従来の概算が低い場合はその値を使います。分割とRAM退避にはこの補正を使いません。

映像と音声の出力latent 1組の容量は、映像行数 × 384 バイト ＋ 音声行数 × 128 バイトです。ステップ 1 は 8 組相当、後続は 10 組相当を見込みます。これは実測から得た換算係数です。合計を 32 MiB単位で切り上げ、プロセスの残りの使用量とメモリ確保の変動分として 1,376 MiBを加えます。推定マージン 512 MiBと利用者の余白は予算判定時に別途加えます。

**較正と照合**　完走 13 件とステップ 1 までの 6 件を使い、計 32 区間での専用VRAMの平均絶対誤差は 576.7 → 190.6 MiBになりました。1376×768 の最初のステップは同じ条件を較正にも使用しました。後続 19 ステップと 864×480 の 362 フレームは新たに計測しました。1536×864・362 フレームは較正範囲を超えた 139,922 行の追加測定です。従来式ではGPU内分割が選ばれるため、補正前の値も標準経路に揃えて再計算しました。

Windows、RTX 4070 Ti SUPER、ComfyUI 0.49.0、`cudaMallocAsync`、`--fast-disk`、FL2VA Pruned ConvRot INT8、`res_multistep` / `simple`、20 ステップ、シード 1261027102026、Spectrum OFF。標準ComfyUIとPlannerで保存・解放処理を共通にし、モデル入力、sigma、各ステップのモデル出力・denoised・latent、最終サンプル、全 362 フレーム、音声PCM、MP4のメディア部分（`mdat`）、再デコードした映像と音声を比較しました。埋め込むワークフロー情報が異なるため、MP4全体のハッシュは異なります。

Windows PDHで対象プロセスの専用VRAMを約 10 ms間隔、Working SetとPrivate Bytesを約 100 ms間隔で記録しました。ステップ 1 はサンプラー入力から最初のステップ通知まで、以降はステップ通知ごとに区切りました。短いピークは取りこぼす可能性があります。CSVの`baseline_`は補正前の予測、`est_`は現行予測、`stock_`は対照の標準ComfyUIの実測です。

**English** — We estimated simultaneous allocations inside standard Kitchen attention and modeled the first and subsequent steps separately. Mean absolute error over 32 calibration intervals fell from 576.7 to 190.6 MiB. The 1376×768 first step repeated a calibration input. Its remaining steps and the 864×480 long run were new measurements. The 1536×864 run tested extrapolation at 139,922 rows. All three runs matched their stock controls, including MP4 media data and decoded output. Embedded workflow metadata differed. We sampled dedicated GPU memory about every 10 ms and process RAM about every 100 ms. Each configuration ran once.

<a id="kitchen-tiled-method"></a>

## Kitchenの分割経路での見積もりと照合

[実測結果](RESULTS.md#kitchen-tiled) · [全 6 件](kitchen-tiled.csv) · [ステップ別](kitchen-tiled-steps.csv)

標準経路の長尺検証と同じ機材、モデル、シード、サンプラー、計測方法を使用しました。各構成 1 回です。画像・音声ガイドを指定せず、分割・退避の両方を測るために利用者の余白を変更しました。1536×864 では分割 4,096 MiB、退避 9,216 MiB、2560×1440 では分割 2,048 MiB、退避 4,096 MiBです。1536×864 の退避では、空き不足で事前に見送った補助テスト 1 件が最初のステップで実行され、合格しました。

**分割時の計算**　56 ヘッドを 28 ずつ処理します。1 グループの量子化済みK/Vとスケール、最大 4,096 行のQと一時出力、残差、回転位置情報、条件入力、保持中のlatentを数えます。GPU内分割では、出力用の全行数 × 7,168 × 2 バイトをVRAMに追加します。退避時はこのバッファがRAMに移ります。

合計を 32 MiB単位で切り上げ、標準経路と共通の固定分を加えます。133,998 行の境界で概算が下がらないように下限を設けた後、32 MiBを追加します。従来の同経路の見積もりを上限とし、予算判定の推定マージンと利用者余白は別に扱います。311・328 フレームの 8 区間で、実測に対する平均絶対誤差は、従来式で 995.1 MiB、実測時の式で 56.3 MiB、32 MiBの補正後で 87.9 MiBでした。補正により、この 8 区間で過小評価はなくなりました。後半や別環境では誤差が変わる可能性があります。

CSVの`route`は実行経路、`replayed_route`はその実行の余白を使って再計算した経路です。`baseline_mib`は従来式、`before_guard_mib`は計測時、`est_vram_mib`は現行式による同一経路のサンプリング予測です。途中計測のRAMは停止までの最大値です。ステップ別のハッシュは照合した各レコードをキー順に整列してJSON化した値のSHA-256です。

**English** — For tiled Kitchen, estimates include one 28-head group, up to 4,096 query rows, retained sampler state and the full output buffer on its selected device. We added one 32 MiB page after observing a 1.6 MiB underestimate. The CSV distinguishes the measured route from the route selected when replaying its budget. Only the 1536×864 pair was compared with stock through completion.

<a id="pregate-private-method"></a>

### PreGateとPrivate Bytesの測り方

[実測結果](RESULTS.md#pregate-private) · [事前テスト 51 件](pregate-private.csv) · [Kitchen完走 3 件](kitchen-tiled-full.csv)

Windows 10、RTX 4070 Ti SUPER、ComfyUI 0.49.0、PyTorch 2.14.1+cu130、`cudaMallocAsync`。各出力のプロセスを対象に、WindowsのPrivate BytesとWorking Setを約 100 ms間隔で取得しました。短い山を取りこぼす可能性があります。

1. 高速ディスクで工程別RAM概算が有効な場合に、PreGateを使う計画の初回実行を見積もります。映像行数と補助検査の 9,768、28,248、110,424 行の最大を使います。検査は順に進み、確保済み領域を再利用します。
2. 最大の検査に必要な容量は、FP32の入力・重み・同時に存在する出力 4 本分と、既存の検査用の余裕 64 MiBから計算し、32 MiB単位で切り上げます。Private Bytesの固定分 4,704 MiBを加えます。これは映像 110,424 行以下の 39 件で、検査中の実測から検査用の容量を引いた最大値 4,678.9 MiBを切り上げた値です。この環境での較正値です。
3. 事前テストと、画像・音声などを含むほかの準備処理の大きい方を準備工程のPrivate Bytesとします。VRAM予算や実行直前の空き確認には加算しません。

CSVの`record`は両表の対応番号です。`calibration`は上記 39 件、`large_rows`は行数がそれより大きい 11 件です。同じマシンの記録で、同じ寸法の別経路や途中計測も含みます。キャッシュ再利用や検査見送りがあった記録は除きました。`error_mib`は事前テストの概算から実測を引いた値です。完走表の`original_prepare_private_mib`は実行時の予測、`estimated_prepare_private_mib`は現行式での予測です。

追加検証の`validation`（記録 51）は 2560×1440・362 フレームの完走時に現行式を使ったため、両列の値が同じです。先行する途中計測（記録 32）と分けて集計しています。専用VRAMは通常の計測に加えて約 10 ms間隔でも記録し、両方で同じピークを観測しました。完走表の`matched_steps_vs_prior_routes`は過去の記録と一致した先頭ステップ数です。記録 21・22 は 2 経路、記録 51 は同じRAM退避経路だけが照合対象です。

モデルを使わない確認では、GPUの予約が 1,024 MiB増えたときにPrivate Bytesが約 1,026 MiB増え、物理RAM使用量の変化は 1 MiB未満でした。別のテストでは、Windowsで実験プロセスの常駐ページを減らした後も、登録済みの 128 MiBの転送領域を使ってGPUとの往復コピーが一致しました。この実験で実生成時の発動元は特定できません。

**English** — With fast disk and phase estimates enabled, Planner estimates cold PreGate private commit from the largest self-test, rounded up to a 32 MiB pool page, plus a 4,704 MiB baseline fitted on 39 records. The preparation estimate uses the larger of this and the other preparation tasks. The 11 larger records came from the same machine. A separate 362-frame validation run (record 51) used the new estimate during generation. Both VRAM sampling intervals (about 100 ms and 10 ms) captured the same peak. The estimate is informational and does not affect VRAM checks or route selection.

<a id="audio-guide-method"></a>

## FL2VAの音声ガイドを使ったピーク予測の検証

[実測表](RESULTS.md#audio-guide) · [設定方法](GUIDE_JA.md#audio-guide-memory) · [完走CSV](audio-guide.csv) · [最初のステップまでのCSV](audio-guide-step1.csv)

**比較条件**　2026-12-24、Windows、RTX 4070 Ti SUPER 16 GB、ComfyUI 0.49.0、PyTorch 2.14.1+cu130、`cudaMallocAsync`、`--fast-disk`。FL2VA Pruned ConvRot INT8、24 fps、`res_multistep` / `simple`、20 ステップ、シード `1261027102026`、Spectrum OFF。48 kHzのステレオ音声から冒頭を切り出し、元の約 14.55 秒を超える部分は無音で補いました。30 秒連続した発話の品質を調べた試験ではありません。

**比較方法**　標準ComfyUIのモデル読み込みと`MiniMaxH3AddGuide`を使った対照と、同じ入力をPlannerに渡した構成を別プロセスで各 1 回実行しました。KitchenはComfy Kitchen、Sparkは`BlockSparseAttention`のspark-attn（保持率 20%）で、それぞれ同じ方式の対照と比較しています。生成後の解放とストリーム保存は共通です。4 条件ともPlannerは標準経路を選択しました。

モデル入力の画像・テキスト・音声latentと配置、初期ノイズ、sigma、各ステップのモデル出力・denoised・latent、最終サンプル、124 フレーム、PCM、MP4のmdat、再デコードした映像・音声が一致しました。ファイル全体のメタデータは比較対象外です。画像なしのKitchenでは、対照に存在しないPlanner固有のログを検査が要求したため、完走履歴と実際のモデル入力にある音声latentで再確認しました。

**測定と集計**　専用VRAMは対象プロセスのWindows PDHを約 10 msごとに、Working SetとPrivate Bytesは約 100 msごとに記録しました。表は観測できた最大値です。音声処理は生成準備に含め、両方のピークを合計していません。音声の全長を処理するVAEのVRAM式、30 秒の上限、実行直前の空き確認は維持しました。RAMは入力波形、リサンプル時の一時領域、使用区間のlatentを区別し、VAE解放後の残りを画像の有無や計算方式に応じて見積もります。

1〜30 秒の 5 条件で最初のステップまで測定し、うち 4 条件を完走して確認しました。平均絶対誤差は各プロセスの実測ピークに対する概算の差の絶対値を 4 条件で平均した値です。CSVの`baseline_`は同じ入力を補正前の式で再計算した値、`est_`は採用した式の値です。音声を使わない場合は 1,040 通りの試算とFL2VA 6 件・Ref2VA 7 件の実行記録で補正前後の計算結果が一致しました。

**English** — Four FL2VA runs with audio matched the corresponding stock backend through all 20 steps, decoded frames and PCM. Both sides used the same cleanup and streaming writer. These inputs were also used for calibration. Two larger runs stopped after step 1. The CSV columns prefixed with `baseline_` and `est_` compare predictions on identical inputs. The input audio was padded with silence beyond 14.55 seconds.

---

<a id="ref2va-method"></a>

## Ref2VAの参照素材とメモリ概算の検証

[実測結果](RESULTS.md#ref2va-inputs) · [入力方法](GUIDE_JA.md#ref2va-memory) · [完走 4 件](ref2va-inputs.csv) · [工程計測 6 件](ref2va-step1.csv) · [再計算 45 件](ref2va-replay.csv)

### 適用条件

同梱の参照向けメモリ制御とQwen W2が有効で、参照のCPU入力・作業領域を取得できる場合に適用します。`cudaMallocAsync`、画像処理後のメモリ解放、PreGate、ストリーム保存、20 ステップの`res_multistep`、Spectrum OFF、外部音声ガイドなしが条件です。条件を満たさない場合は基本の概算を使います。

- **生成準備**　画像・動画のCPU保持量、出力用の空の潜在表現、抽出フレームと奇数枚の補完、リサイズ中に同時に必要な領域を区別します。ディスク読み込み時はトークン数に応じて保持量も補正します。
- **Qwenとサンプリング**　Kitchenの逐次参照でMLPの一時領域の再利用を確認できるときは、実際に必要なテンソルとメモリプールから下限を求めます。Sparkは専用の下限を維持します。短尺用の追加補正は 124 フレーム以下かつ 144,000 行以下が対象で、長尺には外挿しません。
- **経路と参照寸法**　専用VRAMの概算は経路選択に反映されます。自動縮小の幅を決める基準は維持し、確定した参照寸法で経路を計算します。RAMの概算だけでは停止しません。

### 比較した内容

Windows、RTX 4070 Ti SUPER、ComfyUI 0.49.0、`--fast-disk`。864×480・124 フレーム・24 fps、seed `1261027102026`、`res_multistep` / `simple`、20 ステップ、Spectrum OFF。モデルとAttention、参照ファイルの内容・順序、プロンプトを対ごとに揃えました。

1. **純正との一致**　画像 1 枚のKitchen、動画 1 本のSparkは標準ComfyUIでも新たに生成しました。画像 9 枚＋動画 3 本はKitchenとSparkでそれぞれ保存済みの標準出力を使用しました。参照入力、サンプリング入力、全ステップのモデル出力と潜在表現、最終サンプル、音声PCM、全 124 フレーム、MP4の`mdat`、再デコードした映像と音声が一致しました。ファイル全体のメタデータや計算方式間の一致は対象外です。
2. **再確認**　参照画像の順番が異なっていた 2 件は除外し、順番を揃えて再実行しました。検査スクリプトの経路名・版番号の誤判定を修正し、保存済みの比較元に再デコードの記録がない場合は双方のMP4から再計算しました。
3. **調整と検証の区別**　画像 9 枚＋動画 3 本のKitchenは、逐次読み込み時の過大予測を見て適用条件を調整し、再生成しました。残り 3 条件は調整前に生成し、最終的な式で各工程の予測値と選択経路が当時と同じになることを確認しました。各条件の表には 1 回分を掲載しています。
4. **計測**　対象プロセスの専用VRAM、Working Set、Private Bytesを約 100 ms間隔で記録しました。短いピークは取りこぼすことがあります。CSVの`baseline_`は補正前、`est_`は補正後、接頭辞なしは実測です。512 MiBの推定マージンと利用者の余白は含めません。ステップ 1 までの 6 件では、準備と最初のステップだけを比較しました。
5. **再計算**　調整にも使った 45 件は実行時と同じ経路に固定して比較しました。経路名は`stock`がキット標準、`rows_gpu`がGPU内分割、`host`がRAM退避です。経路が変わるかどうかは別途自動選択で調べました。

### CPUでの試算

画像 0～9 枚、動画 0～3 本のうち両方が 0 の場合を除き、動画は一括と逐次の 2 通り。計 69 通りに出力 9 条件、計算方式 2 種類、GPU総容量 5 通りを組み合わせました。6,210 件のうち 4,735 件が予算内、1,475 件は予算外で、実行可否が逆転した例はありません。139 件でKitchenの選択がGPU内分割から標準に変わりました。別に確認した自動縮小 36 件では参照寸法に変更はありません。これらは実生成の件数には含めていません。

**English** — [Four full runs](ref2va-inputs.csv) matched stock ComfyUI with identical input order, seed and backend, including all 20 steps, PCM, frames and decoded streams. We repeated the nine-image, three-video Kitchen run after tuning the streamed Qwen estimate. The other three plans reproduced their original phase estimates and routes under the final formula. The [six partial runs](ref2va-step1.csv) stop after step 1. The [45 earlier measurements](ref2va-replay.csv) contributed to calibration. The additional estimates require the bundled reference and W2 memory controls, `cudaMallocAsync`, vision cleanup, PreGate, streamed saving, 20 `res_multistep` steps, Spectrum off and no audio guide. The short sampling correction covers at most 124 frames and 144,000 rows.

---

<a id="fl2va-method"></a>

## FL2VAの先頭・末尾画像を使った比較

[実測表](RESULTS.md#fl2va-frames) · [20 ステップ完走 4 件](fl2va-frames.csv) · [高解像度のステップ 1 計測 3 件](fl2va-step1.csv)

Windows、RTX 4070 Ti SUPER 16 GB、ComfyUI 0.49.0、FL2VA ConvRot INT8、`cudaMallocAsync`、`--fast-disk`。各回とも新しいプロセスを起動しました。元動画の 0 番と 123 番のフレームを 864×480 のPNGに書き出し、標準側のLoad ImageとPlanner側のH3 Frame Inputに同じ画像を渡しました。全条件でseedは `1261027102026`、124 フレーム、`res_multistep` 20ステップ、Spectrum OFF、外部音声ガイドなしです。

1. **出力の比較**　KitchenとSparkはそれぞれ同じ方式の標準ComfyUIと比較しました。両画像は 2 方式で、先頭のみはKitchen、末尾のみはSparkで生成しました。画像の位置と潜在表現、Qwen出力、初期ノイズ、sigma、各ステップのモデル出力・潜在表現・denoised、最終潜在表現、全フレーム、PCM、MP4の`mdat`、復号後の映像・音声が一致しました。コンテナのメタデータは比較対象外です。
2. **ピークの比較**　対象PIDの専用VRAM、Working Set、Private Bytesを約 100 msごとに記録しました。`baseline_`は補正前の式、`est_`は画像入力用の式、接頭辞なしは実測です。同じ実測値に対する誤差を比較しました。VRAMの余裕 512 MiBと利用者設定の余白は含みません。短いピークは標本の間に発生することがあります。
3. **検証範囲**　`repeat`は補正に使った条件での再生成、`holdout`は補正を決めた後に試した片側画像の条件です。高解像度の 3 件は補正前の実行をステップ 1 で終了し、記録から補正後の値を再計算しました。入力PNGのサイズは共通です。

### 画像入力用の式が適用される範囲

[ガイドの条件](GUIDE_JA.md#fl2va-memory)を満たす場合、Qwenはテキストと画像を合わせたトークン数を使います。7,600 トークンまではメモリ再利用を考慮した値と従来曲線の小さい方、それを超えると従来曲線を使います。7,600 はプロンプトの上限ではありません。画像VAEは直列に動き、今回の全条件でQwenのピークに収まりました。

Kitchenの標準経路では 124 フレーム以下のときに、テンソルの形から求める作業領域と、それ以外のメモリを分けて見積もります。標準経路専用の補正をGPU内分割やRAM退避に流用しません。RAMは入力の確保量、出力寸法、トークン数、経路別の作業領域を使い、生成準備・ステップ 1・以降のステップごとに見積もります。予算判定の余白と実行前の空き確認は同じです。概算が変わると、予算境界付近では選択経路が変わる場合があります。

**English** — The four complete runs used the same source images, seed and settings as their stock counterparts. Each backend was compared with itself. The two `repeat` configurations contributed to calibration. The two `holdout` configurations did not. Compare `baseline_` and `est_` against the same measured peaks in MiB. The separate high-resolution CSV covers only the first step. Above 7,600 combined tokens, Qwen uses the original curve. The Kitchen stock workspace correction applies through 124 frames. [Setup and scope](GUIDE_EN.md#fl2va-memory)

<a id="ram-validation"></a>

## 工程別RAM概算の検証方法（2026-12-24）

[実測結果](RESULTS.md#ram-phases) · [工程別CSV（99 行）](ram-phases.csv)

Windows x64、RTX 4070 Ti SUPER、ComfyUI 0.49.0、20 ステップで、ComfyUIのプロセスを毎回起動し直して測りました。物理RAM使用量とPrivate Bytesは同じPIDから約 100 msごとに記録し、それぞれの最大値を採用しました。サンプル間の瞬間的なピークを見逃すことがあります。

### 比較する記録

- **再計算（`replay`）**　参照パックなし 50 本とあり 45 本。標準 48 本、GPU内分割 21 本、RAM退避 26 本です。5～3,592 フレームのうち 75 本は 124 フレーム、1,790 と 3,592 フレームは各 1 本で 224×224 です。Spectrum ONはSparkの 13 本です。時刻が逆行した 1 本は除外し、再試行を採用しました。旧式・新式とも、実際に使った経路に固定し、モデルの読み込み設定や明示指定された重みの容量を記録から復元しました。
- **追加検証（`validation`）**　式を固定してから、FL2VA ConvRot INT8、シード 1261027102026、`res_multistep`、`--fast-disk`で 4 条件を試しました。Kitchenは 5・73 フレーム、Sparkは 73・124 フレームです。Spark 73フレームは 9,538 行で 12,288 行未満のためdense、124 フレームは 15,783 行で疎Attentionが作動しました。
- **出力の比較**　同じ入力・同じ方式の標準ComfyUIと、サンプラー入力、sigma、各ステップのモデル出力とlatent、最終latent、全フレーム、音声PCM、MP4の`mdat`、再デコードした映像と音声を照合しました。コンテナのメタデータは対象外です。Spark 124フレームは同条件の既存の標準出力を使用しました。Kitchen 5フレームは初回の監査で方式名を判別できず生成前に停止し、監査を修正してから別の実行として記録しました。

### 適用条件と限界

- **工程別表示**　`cudaMallocAsync`を確認でき、20 ステップ、ストリーム保存、先頭・末尾画像なし、外部音声ガイドなし、SpectrumのGPU履歴なしの構成が対象です。Ref2VAには参照入力のCPU容量も必要です。先頭・末尾画像を使う場合は[別の条件](#fl2va-method)で工程別に表示します。音声ガイドを使うFL2VAは[音声併用時の条件](#audio-guide-method)で判定します。どの条件にも当てはまらないときは全体の概算を使います。
- **経路による差**　Sparkは行数と計算時に同時に必要な作業領域を使います。退避時はSparkが 1 行 10,752 バイト、Kitchenが 14,336 バイトで、登録・確保量はそれぞれ 19 本と 7 本で一致しました。Sparkのマッピングは 4 KiB単位で物理RAMに算入し、Private Bytesには含めません。
- **表示と安全確認**　工程ごとの最大値から全体を予測し、デコード・保存は終了までの実測に含めます。RAM概算は実行の可否を決めません。空きRAMの確認は別に行います。GPUやドライバー、追加モデル、ウォームスタートで誤差は変わります。
- **CPU回帰試験**　5～3,592 フレームを 17 刻みで 212 段階、7 解像度、2 方式、SpectrumのON/OFF、読み込み設定 2 種で計 11,872 条件を照合しました。RAM表示値を除く計画と、退避量、ステップ 1 前の空きRAM確認量に変更はありません。停止する設定も含む試算です。

### CSVの読み方

`series`で再計算と追加検証を分けます。`baseline_`は従来式、`est_`は工程別の式、接頭辞のないメモリ列は実測です。`working_set`は物理RAM、`private`はPrivate Bytesを示します。`prepare`・`step1`・`step2_20`ごとに比較でき、`post_sampling`はサンプラー終了からプロセス終了までの観測です。単位は列名末尾のMiBまたはバイトです。`bit_comparison`とハッシュは追加検証だけに記載しています。

**English** — Filter [ram-phases.csv](ram-phases.csv) by `series`. The 95 `replay` rows include calibration runs. The four `validation` rows were measured after calibration. Compare `est_` with measured columns or with `baseline_` for the previous estimator. Working Set and Private Bytes are separate per-process peaks sampled about every 100 ms. Only the four validation rows include stock output checks and hashes. The Spark 73-frame case used dense attention and the 124-frame case used sparse attention. [Results](RESULTS.md#ram-phases)

---

<a id="kitchen-routes"></a>

## Kitchenの標準・GPU内分割・RAM退避を比較

**2 モデル × 2 解像度 × 3 経路の 12 組で、標準ComfyUIのKitchenと出力がビット単位で一致しました。** それぞれのモデル・解像度につき対照 1 本と本キット 3 本、計 16 本の完走記録を使いました。

標準ComfyUIはPlannerを通さずに生成した対照です。キットの「標準」では 56 ヘッドを一括で計算し、Qwenや映像の復元などにはキットの省メモリ処理を使います。残りの 2 経路では 28 ヘッドずつ処理し、結果をGPUまたは固定RAMに置きます。

### 専用VRAMのピーク（MiB）

| モデル | 出力サイズ | 標準ComfyUI | キット・標準 | GPU内分割 | RAM退避 |
|---|---|---:|---:|---:|---:|
| FL2VA | 1920×1088 | 13,662 | 7,866 | 4,057 | 3,956 |
| FL2VA | 2560×1440 | 13,925 | 12,882 | 6,130 | 4,325 |
| Ref2VA | 1920×1088 | 14,075 | 8,664 | 4,408 | 3,858 |
| Ref2VA | 2560×1440 | 14,326 | 13,744 | 6,480 | 4,515 |

2560×1440 のFL2VAでは、GPU内分割からRAM退避にすると専用VRAMは約 1,804 MiB減り、物理RAMは約 1,830 MiB増えました。所要時間は 58 分 34 秒から 72 分 15 秒に延びました。余白を大きくして分割・退避を選ぶときは、システムRAMと生成時間にも余裕を持たせてください。

### 検証条件と一致の範囲

- Windows、RTX 4070 Ti SUPER、ComfyUI 0.49.0、Comfy Kitchen 0.2.44。124 フレーム、24 fps、20 ステップ、`res_multistep`、seed `1261027102026`、Spectrum OFF。FL2VAはテキストのみ、Ref2VAは 864×480 の画像 9 枚と 256×144・56 フレームの動画 3 本。表の寸法は出力サイズです。
- 入力、全 20 回のモデル出力・latent・denoised、最終サンプル、124 フレーム、音声PCM、MP4の映像音声データ（`mdat`）、再デコードした映像と音声を照合しました。ワークフロー情報を含むMP4ファイル全体や、異なる計算方式間の一致は対象外です。
- 各条件の完走記録は 1 本です。余白を変えて各経路を検証しました。2560×1440 の標準経路 2 本は新しい概算式で生成し、他の 14 本は同じ入力で以前に完走した記録を使いました。使用した余白と現在の概算式による自動選択が異なる場合があります。

[16 本の実測CSV](kitchen-routes.csv) · [予測の読み方と実行直前の停止例](RESULTS.md#kitchen-estimates) · [再現条件](#reproduce)

**English** — At 1920×1088 and 2560×1440, all 12 matched comparisons passed against stock ComfyUI with Kitchen. Each model and resolution used one baseline and three kit routes. All 20 steps, latents, 124 frames, PCM, MP4 media payloads and decoded streams matched. The 2560×1440 standard kit runs used the updated estimator. The other 14 runs are prior measurements. See [measurements and headroom](kitchen-routes.csv).

---

<a id="parity"></a>

## 派生モデルを含む 8 組の比較（2026-12-21）

**標準ComfyUIと本キットで、同じモデル、入力、seed、Attentionを使った 8 組すべてがbit一致しました。** KitchenとSparkはそれぞれ対応する標準経路と比較しています。

| モデル | Attention | 専用VRAMピーク（MiB、標準 → 本キット） | 物理RAMピーク（GiB、標準 → 本キット） |
|---|---|---:|---:|
| PinkCherry v1.8 Hybrid | Kitchen | 13,971 → 3,570 | 13.30 → 25.20 |
| PinkCherry v1.8 Hybrid | Spark | 13,811 → 3,608 | 13.97 → 25.17 |
| DaSiWa V5XS | Kitchen | 14,072 → 3,738 | 19.35 → 25.74 |
| DaSiWa V5XS | Spark | 13,784 → 3,608 | 18.69 → 25.52 |
| 標準FL2VA | Kitchen | 13,803 → 3,570 | 13.82 → 25.13 |
| 標準FL2VA | Spark | 13,745 → 3,608 | 14.04 → 25.05 |
| 標準Ref2VA | Kitchen | 14,032 → 3,862 | 40.36 → 25.70 |
| 標準Ref2VA | Spark | 13,963 → 3,798 | 40.61 → 25.49 |

### 比較した条件と範囲

- **環境**　Windows x64、GeForce RTX 4070 Ti SUPER 16 GB、ComfyUI 0.49.0、PyTorch 2.14.1+cu130、Comfy Kitchen 0.2.44。16 GBは計測機の容量です。
- **設定**　864×480、124 フレーム、24 fps、20 ステップ、seed `1261027102026`、`res_multistep` / `simple`、shift 12/3、Spectrum OFF。Sparkは標準経路（keep 20%）。Sparkの分割とRAM退避はこの 8 組に含みません。
- **入力**　PinkCherryと標準FL2VAはテキストのみ。DaSiWaと標準Ref2VAは画像 9 枚と動画 3 本を参照しました。
- **比較方法**　標準側はComfyUIのUNETLoaderとサンプラーを使い、メモリ解放、ストリーム保存、記録方法を共通にしました。全 20 ステップのモデル出力・latent・denoised、最終映像・音声latent、全 124 フレーム、音声PCM、MP4のメディアデータ（`mdat`）と復号内容を照合しました。ワークフロー情報などを含むMP4全体のバイト一致は判定に含めていません。
- **メモリ**　ComfyUIプロセスの専用VRAM（Windows PDH）と物理RAM（Working Set、共有分を含む）を約 0.1 秒間隔で観測した最大値です。短いピークを取りこぼす場合があります。各条件 1 回で別プロセスのGPU負荷も異なるため、速度の比較には使っていません。

<a id="derivative-files"></a>
### 検証した派生ファイル

同名モデルでも量子化や版によって結果は変わります。下記のSHA-256先頭 12 桁はファイルの識別用です。ローダーの許可リストには使用しません。[判定条件と手動選択](GUIDE_JA.md#derivatives)

| ファイル | SHA-256先頭 | 検証結果 |
|---|---|---|
| `PinkCherry_hybrid_v1.8_int8_minimax_h3_pruned.safetensors` | `cff4adf96f50` | FL2VAで手動選択、両経路で一致 |
| `dasiwa_minimax_h3_ref2va_v5xs_pruned_graviton_int8_row-wise_convrot_runtime_mixed.safetensors` | `a1602bd7780c` | Ref2VAで手動選択、両経路で一致 |
| `Minimax-h3_Singularity_x_10Eros-Max_PRISM_int8.safetensors` | `a8023aa1770f` | Ref2VAで手動選択。[別試験](#prism)の 864×480 でKitchen、Sparkともに同じ方式の標準出力と一致 |
| `10Eros_Max_H3_FL2VA-INT8-ConvRot.safetensors` | `964a1e0ff49a` | 標準ComfyUIのみ完走。対象 200 層中 30 層がBF16のため本キットでは読み込み前に除外。比較対象外 |

<a id="reproduce"></a>
### 同じ条件で出力を比較するには

モデル、シード、プロンプト、参照素材、解像度、フレーム数、サンプラー、ステップ数を揃えます。計算方式もKitchen同士、Spark同士で比較し、Spectrumの設定を揃えてください。

**シードと起動条件**　同梱の 7 作例は「シード」が`randomize`です。比較前に生成後の動作を`fixed`にして同じ数値を指定し、起動オプションも記録してください。直近のPreGate用 50 記録と 2560×1440・362 フレームのKitchen並行転送 1 記録は、FL2VA 43 件、Ref2VA 8 件のすべてで`--use-ck-attention --fast-disk`が有効でした。別の試験には各表の条件を使ってください。[起動例](GUIDE_JA.md#launch)

[保存済み入力 51 件の比較表](storage-estimates.csv)では、RAM計算の設定だけを自動と高速ディスクで切り替えると、51 件中 21 件で表示値が変わりました。差の絶対値は物理RAMで最大 520 MiB、Private Bytesで最大 1,203 MiBでした。全工程のVRAMピークの概算と選択結果は 51 件すべて同じです。これは概算同士の比較です。設定を変えた場合の実使用量、速度、出力の変化は測っていません。

**Reproducing a run** — Change the seed control from `randomize` to `fixed` and enter the same seed for both runs. Record ComfyUI launch flags. All 50 recent PreGate records and the 2560×1440, 362-frame Kitchen overlap run (43 FL2VA and 8 Ref2VA records in total) used `--use-ck-attention --fast-disk`. See [launch examples](GUIDE_EN.md#launch) and check each table for its own conditions.

[Replaying these inputs](storage-estimates.csv) with only the planner’s RAM setting changed between automatic and fast disk gave different estimates in 21 of 51 records. The largest absolute differences were 520 MiB for working set and 1,203 MiB for Private Bytes. Estimated peak VRAM and route selection were unchanged in all 51. This replay compared predictions only. We did not rerun generation to measure the effect of these settings.

Kitchenの出力は、同じシードでもComfy Kitchenのバージョンによって変わることがあります。上の 8 組では**Comfy Kitchen 0.2.44**と[H3-Optimizationsの検証コミット`cbb2ff0`](GUIDE_JA.md#h3-optimizations)を使用しました。再現用には、ComfyUIやPyTorchの版、GPUとドライバーの情報も記録してください。

**English** — All eight pairs matched stock ComfyUI using the same backend at 864×480, 124 frames and 20 steps, with Spectrum off and standard Spark at 20% keep. The table shows peak dedicated VRAM (MiB) and peak physical RAM (GiB), stock → kit. We compared the media payload and decoded output, excluding MP4 metadata. Kitchen results can vary with the Comfy Kitchen version. To reproduce the tests, use Comfy Kitchen 0.2.44 and [H3-Optimizations revision `cbb2ff0`](GUIDE_EN.md#h3-optimizations).

---

<a id="spark-phases"></a>
## Sparkの工程別見積もりと出力照合（2026-12-24）

[解像度別の結果](RESULTS.md#spark-phases) · [実測 6 件](spark-phases.csv) · [予算別の試算 30 件](spark-budgets.csv)

### 実生成と照合した項目

Windows、RTX 4070 Ti SUPER 16 GB、ComfyUI 0.49.0、`cudaMallocAsync`、20 ステップ、Spectrum OFF、seed `1261027102026`で比較しました。FL2VAはテキスト入力だけで 5 条件、Ref2VAは画像 9 枚と動画 3 本で 1 条件です。標準側ではComfyUIの`BlockSparseAttention`でSparkを選び、保持率を 20% にしました。工程間の解放とストリーム保存は共通です。5fでは 1,210 行のため、両方とも密なAttentionを使用しました。

- FL2VAは比較元も同時期に生成し、Ref2VAは参照ファイルの内容を照合して既存の標準出力を使用しました。Ref2VAは初回に検査用スクリプトが参照数を誤判定したため、検査側の試験名の扱いだけを直して再実行しました。
- 比較したのは条件付け、ノイズ、sigma、各ステップのモデル出力・latent・denoised、最終サンプル、全フレーム、音声PCM、MP4の`mdat`と再デコードした映像・音声です。コンテナのメタデータは照合対象外です。
- 試験中に見積もりを段階的に調整しました。最終の式で 6 条件を再計算し、選択経路とその経路の工程別概算、RAM概算が生成時と一致することを確認しました。最終版で全条件を再生成したものではありません。
- 専用VRAM、Working Set、Private Bytesは対象プロセスを約 100 ms間隔で計測しました。短い工程ではピークを取り逃す可能性があります。たとえば5fの自己試験中の最大標本は 2,001 MiBで、試験終了時にPyTorchが予約していた 2,464 MiBより小さい値でした。音声復号と映像保存の順序を確認できた場合、音声の概算欄には両工程の大きい方を使います。

### 工程ごとの適用範囲

Spark、20 ステップ、`cudaMallocAsync`、先頭・末尾画像なし、音声ガイドなしの条件で適用します。Ref2VAの参照パックは使用できます。 先頭・末尾画像を使う場合は[画像入力用の条件](#fl2va-method)を参照してください。 音声を使う場合は[音声ガイドの条件](#audio-guide-method)が適用されます。

| 工程 | 見積もりに使う条件 |
|---|---|
| 最終層の事前試験（PreGate） | 順番に試すサイズのうち最大の必要量を 32 MiB単位で切り上げ、開始時の基準量を加えます。 |
| Ref2VAのQwen | 作業領域の再利用条件を確認し、4,146～6,635 トークンの実測と中間テンソルの必要量を使います。画像特徴の結合分はパッチ数から求めます。 |
| サンプリング | 12,288～43,125 行では、2 ステップ目以降の共通部分の計算に 15,783 行の下限を使います。Spark固有の作業領域は実際の行数で計算します。初回の分割処理には別の余裕を見込みます。 |
| 映像の復号・保存 | ストリーム保存時は解像度と尺に応じた値を切り上げ、最低 3,712 MiBを見込みます。Spectrumの分は一度だけ加算します。 |
| 音声復号 | 尺による増加を別に見積もり、長尺で映像より大きくなる場合も予算判定に含めます。 |

**計算のみの検査**　縦長・横長・正方形の計 1,084 寸法、5～3,592fの 212 通り、Spectrum ON/OFFの合計 459,616 条件で画面側と実行側の計算 32 項目が一致しました。さらに 5 解像度を縦横に入れ替え、8・10・12・16・24 GiBの設定で全尺とSpectrum ON/OFFを調べました（21,200 条件）。余白は 2,048 MiB、見積もり誤差マージンは 512 MiBです。キュー投入後に初めて分かる参照内容は実行側で計算します。

**English** — The six 20-step tests used Spark with Spectrum off and compared every step, frame and audio sample against stock ComfyUI. Five used text-only FL2VA. Ref2VA used nine images and three clips with an existing control. The five-frame case used dense attention. We replayed the final estimator on the recorded inputs and confirmed the same route and per-phase estimates. The longest runs at 224×224 establish memory use and parity only. We simulated 459,616 combinations of dimensions, length and Spectrum settings, plus 21,200 budget checks. GPU measurements used one 16 GB card.

---

<a id="kitchen-small"></a>
## Kitchenの低解像度での検証条件（2026-12-24）

[概算と実測の比較](RESULTS.md#kitchen-small) · [7 条件のCSV](kitchen-small.csv)

- **環境**　Windows、RTX 4070 Ti SUPER 16 GB、ComfyUI 0.49.0、`cudaMallocAsync`。各回サーバーを新しく起動し、124 フレーム、20 ステップ、シード `1261027102026`、Spectrum OFFで生成しました。7 条件ともPlannerがKitchenの標準経路を自動選択しました。
- **入力**　Comfy-OrgのFL2VAとPinkCherry v1.8 Hybridはテキストのみ、Comfy-OrgのRef2VA、DaSiWa V5XS、Singularity × 10Eros Max PRISM INT8は共通の画像 9 枚と動画 3 本を使用しました。プロンプトは各系統内で共通です。5 ファイルとも本体の主要な投影 200 個がINT8でした。派生 3 種は手動で選びました。
- **一致した範囲**　同じモデルの標準ComfyUIを比較元にし、4 条件は既存の対照を利用、3 条件は新たに生成しました。Qwen出力、sigma、初期ノイズ、全 140 ステップのモデル出力・latent・denoised、最終サンプル、868 フレーム、音声PCM、MP4のメディアデータ（`mdat`）と再デコード結果が一致しました。MP4全体のバイト一致は判定に含めていません。
- **測定**　WindowsのPDHで対象プロセスの専用VRAMを約 100 msごとに記録しました。PRISM 864×480 の初回は記録時刻が逆行したため、再測定の値だけを集計しました。出力は同じでもピークは初回より 224 MiB高くなりました。864×480 の標準 2 モデルとPRISMは以前にも測定した入力で、全件が未知の条件ではありません。
- **計算方法**　自己検査（PreGate）は順に実行されるため、再利用できる領域には最大の検査分を見込みます。Ref2VAでは条件を満たすときにQwenのトークン数から言語処理のピークを推定し、画像特徴を連結する際の一時領域も計上します。短い生成向けのサンプリング補正は、124 フレーム以下、20 ステップ、Spectrum OFF、PreGateとストリーム保存が条件です。先頭・末尾画像や音声を併用する場合は、それぞれ[画像入力](#fl2va-method)や[音声ガイド](#audio-guide-method)の適用条件も確認します。Ref2VAでは参照素材の省メモリ処理も必要です。

**English** — The [seven comparisons](RESULTS.md#kitchen-small) used fresh ComfyUI servers, Kitchen with `cudaMallocAsync`, 124 frames, 20 steps and Spectrum off. FL2VA and PinkCherry used text only. Ref2VA, DaSiWa and PRISM used nine images and three clips. Each case matched stock ComfyUI for the same checkpoint across all steps, frames, PCM and media payloads. We used four existing controls and three new ones. We repeated one PRISM measurement after a clock discontinuity and used only the repeat. Three inputs had been measured previously.

---

<a id="prism"></a>
## Singularity × 10Eros Max PRISM INT8の追加検証（2026-12-23）

**864×480・124 フレームで、KitchenとSparkの各 3 経路が、それぞれ同じ方式の標準ComfyUIとビット単位で一致しました。** 上の 8 組とは別の 6 組です。各方式で標準ComfyUIの出力 1 本を 3 経路の共通の比較元にしました。

- **モデル**　対象 200 層すべてがConvRot INT8（グループサイズ 256）のPRISMを[Ref2VAで手動選択](GUIDE_JA.md#derivatives)しました。試験したファイルのSHA-256は`a8023aa1770ffaf689e5141f655a0a4cd6688296f67fa01819d6f4b06a77f188`です。
- **共通条件**　ComfyUI 0.49.0、PyTorch 2.14.1+cu130、参照画像 9 枚と動画 3 本、24 fps、20 ステップ、seed `1261027102026`、`res_multistep` / `simple`、映像・音声のshift 12/3、Spectrum OFF。
- **Kitchen**　標準ComfyUIのKitchenと、Plannerの標準・GPU内分割・RAM退避を比較しました。既定の余白 2,048 MiBでは標準経路が自動で選ばれました。GPU内分割は余白を 10,000 MiBに設定し、RAM退避は余白 2,048 MiBのまま検証用に候補をRAM退避に限定しました。
- **Kitchenの経路確認**　標準とRAM退避の計測スクリプトに方式名の誤記があったため、入力設定・実行記録・実際のKitchen呼び出しを照合しました。Plannerの標準経路では 1,000 回、RAM退避では 14,000 回の呼び出しを記録しました。
- **Sparkの比較元**　標準ComfyUIの参照処理、サンプラー、`BlockSparseAttention`（`spark-attn`、保持率 20%）を使用しました。動画の保存と工程ごとのメモリ解放はPlanner側と共通です。
- **Sparkの経路選択**　Plannerの標準経路は余白 2,048 MiBで自動選択されました。追加の 2 本も同じ設定で、検証時のみGPU内分割では標準を、RAM退避では標準とGPU内分割を候補から外しました。VRAM予算、実行直前の空き確認、環境チェックは維持しました。
- **Sparkの実行記録**　Sparkの各試験で 50 ブロック × 20 ステップの計 1,000 回のAttentionを確認しました。分割した 2 経路では各回とも 56 ヘッドを 14 ずつに分け、各試験で計 4,000 回のコア計算と 8,000 回のタイル計算を記録しました。
- **一致した範囲**　参照入力とサンプラー入力、全 20 ステップのモデル出力・latent・denoised、最終サンプル、全 124 フレーム、音声PCM、MP4のメディアデータ（`mdat`）と再デコード結果を照合しました。MP4には生成設定も記録されます。設定やデータ位置が異なるため、ファイル全体のハッシュは一致しません。
- **長尺試験**　KitchenのGPU内分割で同じ参照素材を使い、1920×1088・362 フレームの音声付き動画を保存しました。標準経路の対照を取っていないため、この条件での一致は未確認です。

**English** — All three routes for each backend matched their respective stock ComfyUI runs at 864×480 and 124 frames. We used nine images, three clips, 20 steps and Spectrum off. Spark retention was 20%. Planner selected the standard route for both backends with 2,048 MiB of headroom. We used 10,000 MiB for Kitchen GPU splitting and restricted the candidate list for Kitchen RAM offload and both alternative Spark routes. All steps, frames, PCM, MP4 media payloads and decoded outputs matched their controls. Embedded workflow data and offsets differed. The longer Kitchen run at 1920×1088 and 362 frames had no stock control.

[メモリと時間 / Memory and time](RESULTS.md#prism) · [9 runs (CSV)](prism.csv)

---

<a id="resolution"></a>

## Ref2VAの解像度別比較（2026-12-18）

この表では画像 9 枚と動画 3 本を参照しました。解像度が同じ場合も、上の 8 組とは別に計測しています。

### 1. 試験条件

| 項目 | 条件 |
|---|---|
| **計測日・環境** | 2026-12-18 / Windows x64 / NVIDIA RTX 4070 Ti SUPER 16 GB / ComfyUI 0.49.0 / Python 3.13.14 / PyTorch 2.14.1+cu130 |
| **出力設定** | 124 フレーム（24 fps・約 5.17 秒）、通常 20 step、`res_multistep` / `simple`、denoise 1、shift 12/3、Spectrum OFF |
| **共通の参照素材** | 864×480 の静止画 **9 枚** ＋ 256×144・56 フレーム・24 fpsの動画 **3 本**（出力解像度によらず共通。追加LoRA・外部音声ガイドなし） |
| **計測回数・方法** | 各構成につき 1 回分の値を掲載。約 0.1 秒間隔でComfyUIプロセスのピークを観測し、計測処理を含む時間を記録しました。 |

- **測定方法**　専用VRAMはComfyUIプロセス専用のGPUメモリです。物理RAM使用量（ピーク）は、ComfyUIが物理メモリ上に持つ領域（Working Set、共有分を含む）の観測最大値です。プライベートコミット量（ピーク）は、プロセス専用にコミットされた領域（Private Bytes）の観測最大値で、物理メモリに載っていない分も含みます。**2つの値は重なるため、足し合わせません。** 短いピークはサンプリング間隔によって取りこぼす場合があります。実行時間はComfyUI履歴の開始から成功までで、サーバー起動時間は除きます。
- **再現時の注意**　この計測を再現する場合は[H3-Optimizations（mainの検証時点`cbb2ff0`）](https://github.com/Zironic/H3-Optimizations/tree/cbb2ff0b42c35b787de309932528333d1dd86f43)を使用してください。[Lower VRAMの処理とbit一致の関係](GUIDE_JA.md#h3-optimizations)を参照してください。
- **素材の扱い:** 入力メディアは非公開のため配布物に含みません。本資料は比較手法と実測結果の記録であり、公開データセットではありません。

---

### 2. 標準経路（Stock）と本キット（Kit）の実測比較

| 出力解像度 | Attention | 経路 | 専用VRAM (MiB) | プライベートコミット量（ピーク） (MiB) | 物理RAM使用量（ピーク） (MiB) | Sampling (秒) | 全体時間 (秒) |
|---|---|---|---:|---:|---:|---:|---:|
| **864×480** | Spark | 標準 (Stock) | 13,963 | 56,118 | 41,585 | 213.99 | 262.51（4分23秒） |
| **864×480** | Spark | **本キット (Kit)** | **3,830** | **29,550** | **26,091** | 222.18 | 278.75（4分39秒） |
| **864×480** | Kitchen | 標準 (Stock) | 14,032 | 55,865 | 41,326 | 216.79 | 270.45（4分30秒） |
| **864×480** | Kitchen | **本キット (Kit)** | **3,894** | **28,638** | **26,313** | 453.40 | 509.51（8分30秒） |
| **1376×768** | Spark | 標準 (Stock) | 13,940 | 56,041 | 41,626 | 394.85 | 446.86（7分27秒） |
| **1376×768** | Spark | **本キット (Kit)** | **4,853** | **31,348** | **26,134** | 411.21 | 480.36（8分00秒） |
| **1920×1088** | Spark | 標準 (Stock) | 14,019 | 56,238 | 41,700 | 825.02 | 914.90（15分15秒） |
| **1920×1088** | Spark | **本キット (Kit)** | **7,461** | **34,007** | **26,208** | 786.56 | 877.78（14分38秒） |

### 結果のポイントと検証範囲

- **出力の完全一致範囲:** 同じAttention方式のペア（SparkのStock vs Kit、KitchenのStock vs Kit）において、**全 20 回のモデル出力、途中および最終latent、復号後の全 124 フレーム、音声PCM、MP4内の映像・音声ストリームデータが完全一致**しました（MP4コンテナの`moov`メタデータが異なるためファイル全体のハッシュは異なります。またSparkとKitchenの相互間では出力は一致しません）。
- **どこでメモリが減っているか:** 上記のSpark 3条件はいずれも予算内に収まったため、Plannerは分割なし（**標準Spark**）を選択しています。つまりここでの大幅なVRAM・RAM削減は、**参照処理・QwenのVBAR制御と工程別モデル常駐解放**による効果です（Spark分割DLLやRAM退避経路自体の検証は[RESULTS.md](RESULTS.md)側の試験で行っています）。
- **Kitchenの速度差について:** メモリ優先のKitchenはヘッド 2 分割・最大 4,096 行単位で処理したため、864×480 では後半 1 step平均が 10.02 秒 → 22.50 秒へ増加しました（他プロセス負荷やディスクキャッシュ差も含まれるため、時間差のすべてを単一処理の影響とは断定できません）。
- **最小GPU容量についての注意:** プロセス専用VRAMが 3,830 MiBでも、4 GB GPUで動作することを意味しません。他のGPU・ドライバー・LoRA・連続実行時の同一性は未確認です。

---

### 3. Plannerの予測値と実測値の比較（本キット）

以下は測定時の値です。現在の概算は[Sparkの検証](RESULTS.md#spark-phases) と[Kitchenの検証](RESULTS.md#kitchen-small) にまとめています。VRAM予測値は、別枠の誤差マージン（512 MiB）を加算する前の工程ピーク予測値です。

| 出力解像度 | Attention | 専用VRAM予測 / 実測 (MiB) | プライベートコミット量（ピーク） 予測 / 実測 (MiB) | 物理RAM使用量（ピーク） 予測 / 実測 (MiB) |
|---|---|---:|---:|---:|
| **864×480** | Spark | 4,320 / 3,830 | 29,780 / 29,550 | 25,765 / 26,091 |
| **864×480** | Kitchen | 4,320 / 3,894 | 28,589 / 28,638 | 26,110 / 26,313 |
| **1376×768** | Spark | 4,951 / 4,853 | 31,160 / 31,348 | 25,811 / 26,134 |
| **1920×1088** | Spark | 7,570 / 7,461 | 33,854 / 34,007 | 25,886 / 26,208 |

- **区間別の誤差と余白の重要性:** ジョブ全体のピークVRAMはすべて予測値以下に収まりましたが、864×480 の「映像復号・保存」単体フェーズでは予測 3,564 MiBに対して実測がSparkで約 3,613 MiB（+49 MiB）、Kitchenで約 3,575 MiB（+11 MiB）となりました。RAMも概算をわずかに上回る場合があります。必ず余白（Headroom）を残して運用してください。

---

<a id="english-summary"></a>
## English Summary

[Long Kitchen validation](#kitchen-long-method) covers two full FL2VA comparisons. [Audio guide validation](#audio-guide-method) covers four full comparisons and two first-step probes. [RAM validation](#ram-validation) covers four stock comparisons and 95 replays. [Spark validation](#spark-phases) covers six additional cases. [Kitchen estimate validation](#kitchen-small) covers seven additional cases. [PRISM parity test](#prism) — All three Kitchen routes and all three Spark routes matched their respective stock outputs at 864×480. The longer PRISM Kitchen run at 1920×1088 has no stock comparison.

- **Scope:** Four paired single-run comparisons between stock ComfyUI (`Stock`) and this kit (`Kit`) on Windows x64, RTX 4070 Ti SUPER 16 GB, ComfyUI 0.49.0, Python 3.13.14, PyTorch 2.14.1+cu130 (2026-12-18). All runs generated **124 frames at 24 fps** (20 steps, `res_multistep` / `simple`, denoise 1, shift 12/3, Spectrum OFF, no extra LoRA or audio guide) using the exact same prompt, seed, nine 864×480 images, and three 256×144 56-frame 24 fps video clips. Input media are private and not distributed. To reproduce these runs, use [the tested H3-Optimizations revision](GUIDE_EN.md#h3-optimizations).
- **Memory metrics** — Peak physical RAM usage (Working Set) includes shared pages in physical memory. Peak private commit (Private Bytes) includes committed private memory even when it is outside physical RAM. **The measures overlap. Do not add them.**
- **Equivalence:** Within each matched backend pair (`Spark` Stock vs. Kit; `Kitchen` Stock vs. Kit), all 20 step outputs, intermediate/final latents, all 124 decoded frames, audio PCM, and MP4 media payloads matched identically (MP4 container `moov` metadata differs; Spark and Kitchen outputs differ from each other).
- **Routes in the four Ref2VA comparisons** — The planner selected standard Spark in all three Spark runs. Memory reductions here come primarily from reference handling, Qwen VBAR windowing and phase-by-phase model release. The 864×480 Kitchen run used two head groups and up to 4,096 rows per chunk. See [Kitchen route comparisons](#kitchen-routes) for the separate three-route tests.
- **Estimate Accuracy & Headroom:** Full-run VRAM predictions stayed above observed process peaks in all four runs (before adding the separate 512 MiB margin), though the video decode/export phase at 864×480 exceeded its individual phase estimate by ~49 MiB on Spark and ~11 MiB on Kitchen, and peak physical RAM usage slightly exceeded estimates. Always keep VRAM and system RAM headroom.
