# ホログラフィ測定値の熱雑音による不確かさ

Linux・WSL 向けの高速版と beam_184F による実測は [C++・Fortran・Rust の比較と実行方法](mc_native/README.md) を参照。
従来の自動選択はそのまま使えます。

## 実行

```bash
python3 Holography.py --in I26184Y/beam.txt --out I26184Y/results \
  --antenna 32 --mc-trials 300 --mc-seed 42
```

`--mc-trials` は既定0（通常解析のみ）、実行時は2以上です。まず30回程度で確認し、最終評価には300回程度から試行数を増やして標準偏差が安定するか確認してください。`--mc-seed` を省略しても、実際に使用したシードを `summary.json` に保存します。

YI_Holography.sh、autoHolo.shにも同じ2オプションを指定できます。解析サーバー側のPythonファイルとシェルも更新してください。

```bash
./YI_Holography.sh I26184Y --antenna 32 --after-corr --mc-trials 300 --mc-seed 42
./autoHolo.sh I26184Y --antenna 32 --mc-trials 300 --mc-seed 42
```

## スライスのエラーバー

`--slice-beam` または `--slice-aperture` を指定すると、既定で200回の試行から振幅と位相の1σを計算します。`--slice-error-trials N` で試行数を変更でき、`0` でエラーバーを省略できます。シードの既定値は0で、`--mc-seed` で変更できます。

振幅は表示と同じdB換算での標本標準偏差、位相は角度の折り返しを考慮した円統計の標準偏差です。dB基準振幅と座標は通常解析で決めた値を使います。試行ごとにON補正と複素格子平均を行い、開口面の断面ではさらに欠損セル補間、IFFT、180度補正と位相平面の再推定を行います。積分済みビームでは入力の格子点SNRに基づく雑音を伝播します。積分前の個別ON補正の不確かさは元の観測ファイルが必要です。

誤差は個別図と `pdf/slice_report.pdf` に描き、`slice/slices.csv` と `aperture_amplitude_slice/slices.csv` の `amplitude_db_sigma`、`phase_deg_sigma` に保存します。エラーバーは独立な熱雑音を仮定した点ごとの推定値です。

## 計算内容

各元測定点（ON 点を含む）の複素相関値を B=A exp(i phi) とし、実部と虚部に独立なガウス雑音を加えます。

```
B_trial = B + sigma * (u + i*v)
u, v: 独立な平均 0・標準偏差 1 の正規乱数
```

SNR の分母の定義を `--mc-snr-definition` で指定します。

- `mean-amplitude`（CLI の既定値）: `sigma = sqrt(2/pi) * A/SNR`。分母が複素雑音の振幅の平均の場合です。円対称な複素ガウス雑音では振幅がレイリー分布に従い、平均振幅は各直交成分の標準偏差の sqrt(pi/2) 倍です。
- `quadrature`: `sigma = A/SNR`。分母が実部または虚部の標準偏差の場合で、従来の計算を再現します。Python 関数 `noise_sigmas` の省略時も従来値を維持します。

公開 Rust 版 frinZ の [analysis.rs](https://github.com/M-AKIMOTOO/frinZ/blob/c51aa7e6db25d91430500868acb15df8e27f2465/src/frinZmain/analysis.rs) では、複素残差の絶対値を平均して雑音レベルを求めています。この定義に合わせて CLI の既定値を変更しました。実際にデータを生成した実行ファイルの版とモードに適合する定義を選んでください。Python 版の frequency モードにある振幅切り詰めを伴う雑音推定には、この係数をそのまま適用できません。

```bash
python3 Holography.py --input beam.txt --output results \
  --mc-trials 1000 --mc-seed 20261021 --mc-snr-definition mean-amplitude
```

新しい SNR オプションを選ぶ場合は上のように Python コマンドへ直接指定します。シェルラッパーがこの追加オプションを転送するとは限りません。

複素数に雑音を加える方式とします。振幅・位相へ別途乱数は加えません。34 m測定では従来どおり入力位相を反転した複素数に雑音を加えます。

各試行で ON 振幅の補間と規格化、ON 位相の unwrap、ON間の線形補間（`--on-phase-linear-fit` 時は一次回帰）、位相補正、セル内の複素平均、欠損セルのnearest補間、IFFT、既存の180度位相補正、開口面の平面フィットと除去、鏡面誤差・RMSの算出を行います。これらの主要数値処理は通常解析と共通関数です。試行ごとの図は作りません。

座標、ピーク移動量、走査点の採用、ON採用点、RMS領域は通常解析で決まったものに固定します。`--on-amp-min` と `--exclude-on-time` も元データで決めたON選択を固定します。雑音によって選別や位置合わせをやり直す不確かさは含みません。ONの値自体は毎試行揺らし、同じONを参照する測定点への共通誤差を伝播させます。

SNRが0などでA/SNRを求められない点は、同じ積分時間（Length差1e-6秒以内）の有効点から求めたsigmaの中央値で補い、警告とCSVで明示します。その積分時間に有効な点がなければ停止します。

## 出力（output/monte_carlo/）

- `summary.json`: 設定・乱数シード、通常解析のRMS、試行RMSの平均・標準偏差・16/84パーセンタイル、補完点数、SNR 定義と換算係数、RMS／平面フィット領域内の位相分岐変更画素数。
- `rms_trials.csv`: 試行ごとの開口全体と半径2–12 mのRMS [mm]。
- `pixel_uncertainty.csv`: 各画素の座標、振幅SD、IFFT直後の位相の円統計SD、tilt除去後の位相SD、鏡面誤差SD [mm]・16/84パーセンタイル、RMS採用マスク、位相補正分岐の変化頻度。
- `noise_sigma.csv`: 使用した測定点のEpoch・Amp・SNR・Length・sigmaと、補完したか／ONとして使用したか。
- `uncertainty_maps.npz`: 上記の配列、通常の開口面・鏡面誤差、各試行の鏡面誤差、RMS、座標・マスク。鏡面誤差配列は `(trial, y, x)`。
- `aperture_amplitude_std.png`, `aperture_raw_phase_std.png`, `aperture_tilt_phase_std.png`, `surface_error_std.png`: 画素ごとの不確かさ。
- `surface_error_std_aperture.png`: 開口内のRMS採用画素に絞った鏡面誤差SD図。
- `phase_branch_change_fraction.png`: 既存の±135度位相補正の分岐を、通常解析と異なる側に選んだ試行の割合。
- `rms_distribution.png`: 上段が開口全体、下段が半径2–12 mのRMS分布。実線は通常解析のRMS。

図のPDFは `output/pdf/monte_carlo/` に保存します。全域の不確かさ配列はマスクせず残し、RMS計算は指定アンテナ径内の円周にかかる画素と中心3 m四方を除外する、従来と同じマスクで行います。中心サイズは `--center-block-size` に従います。ここでの「画素」は実際の鏡面パネルを分割して求めた値ではありません。

## 数値の解釈と範囲

標準偏差は試行間の標本標準偏差（ddof=1）です。測定の不確かさなので、試行数の平方根で割りません。`surface_std_mm` は画素ごとの変位の不確かさ、`full_aperture.std_mm` は鏡面全体のRMSという統計量の不確かさであり、異なる量です。

例えば通常のRMSが1.146 mm、試行RMSのSDが0.007 mmなら、熱雑音に対するRMSのばらつきは約0.007 mmです。16–84%は試行結果の分位点であり、観測した値を中心に雑音を加えるこの計算から、真値の厳密な信頼区間が保証されるわけではありません。元観測に含まれる雑音を取り除いた真の鏡面形状を推定する処理でもありません。

IFFT直後の位相は±180度の折り返しを考慮した円統計を使います。tilt除去後の位相と鏡面誤差は通常解析と同じ数値定義でばらつきを計算します。既存の±135度の境界をまたぐ画素では分布が二峰性になる可能性があるため、分岐変化頻度とパーセンタイルも確認してください。

評価するのは測定点ごとの独立な熱雑音です。駆動遅延、位置・スキャン速度、光学モデル、補正しきれない装置ドリフトの誤差は含みません。積分時間より開始刻みが短い測定では積分区間が重なり、点間に雑音相関があります。この実装はその相関を含まないため、区間重複を検出した場合に警告し `summary.json` に記録します。そのデータの厳密な不確かさ評価には、非重複積分の入力または点間雑音の共分散モデルが必要です。


## 検証

`python3 -m unittest discover -s tests` で SNR 換算、ON 振幅規格化、固定座標の時刻補正などを検証します。雑音定義の変更はモンテカルロで加える雑音量だけに作用し、通常解析の RMS は変えません。観測に用いた SNR 定義が未確認の場合、出力の不確かさは選択した雑音モデルを条件とする推定値として扱ってください。
