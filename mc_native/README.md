# beam_184F の熱雑音モンテカルロ

Linux・WSL 上で、既存の `Holography.py` から C++、Fortran、Rust の計算処理を選択できる。
入力の読み込み、ON の選定、評価領域、出力形式は従来の解析と共通。
`--mc-backend` を省略したときは従来の自動選択を維持する。

## 184F を計算する

リポジトリのルートで実行する。通常の Python 環境（NumPy、SciPy、pandas、Matplotlib）に加え、
make、g++、OpenMP、倍精度 FFTW3 の開発用ヘッダーとライブラリが必要。
Fortran を使う場合は gfortran、Rust を使う場合は rustc（Edition 2021 対応）を用意する。
Ubuntu の共通パッケージ名は `build-essential libfftw3-dev`。
指定した処理だけをローカルでビルドする。

```bash
# 300 試行、Fortran、seed 42、8 ワーカー
bash mc_native/run_184f.sh test_data/beam_184F.txt results/184F-300

# 1,000 試行、Rust、seed 42、8 ワーカー
bash mc_native/run_184f.sh test_data/beam_184F.txt results/184F-1000 1000 rust 42

# C++ のみをビルドして使う例
HOLOGRAPHY_MC_WORKERS=4 bash mc_native/run_184f.sh test_data/beam_184F.txt results/184F-cpp 300 cpp 42
```

引数は入力ファイル、出力先、試行数、実装、乱数シードの順。省略時は常に 300、fortran、42。
出力先は実行ごとに別のディレクトリを指定する。元の観測ファイルは同梱していない。
`monte_carlo/` に通常の CSV、NPZ、図、summary.json と、再計測用の inputs.npz を保存する。
inputs.npz は観測値と較正情報を含むので取り扱いに注意する。

184F 以外の観測では必要なオプションを個別に指定する。

```bash
make -C mc_native cpp
python3 Holography.py --input beam.txt --output results/example --antenna 32 \
    --mc-trials 300 --mc-seed 42 --mc-backend cpp
```

新実装の対象は `--mc-trials` の線形 ON 補間と振幅規格化を使う経路。
ON 位相の直線回帰、cubic、pchip を使う場合は従来の `auto` を使う。
スライスのエラーバーとベイズ推定には影響しない。指定した共有ライブラリがない場合はエラーを返す。
別の CPU へ移す場合はソースから `make -B -C mc_native cpp` などで再ビルドする。

## beam_184F.txt での計測結果

2026-12-23、基準コミット `ac31515`。山口32 m鏡、Az 走査、代表仰角57度、
8.448 GHz、停止 ON 15点のみ、81 × 81 格子、SNR 定義 mean-amplitude、seed 42。
表はモンテカルロ関数の実時間の中央値（ms）。各行で乱数生成から全試行の復元、RMS、画素別の標準偏差、
円統計、16・84パーセンタイルまでを含む。ビルド、観測ファイルの読み込み、通常解析、作図とファイル保存は計測外。

| 試行数 | ワーカー上限 | 計測回数 | NumPy/SciPy | 従来の C++ 併用 | 新 C++ | Fortran | Rust |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 300 | 1 | 11 | 287.101 | 229.898 | 199.881 | 206.327 | **197.212** |
| 300 | 4 | 21 | 250.417 | 166.960 | **77.936** | 81.463 | 78.383 |
| 300 | 8 | 17 | 253.146 | 164.023 | 71.935 | **71.730** | 72.058 |
| 1,000 | 4 | 11 | 861.409 | 557.078 | **263.822** | 279.327 | 266.515 |
| 1,000 | 8 | 11 | 850.266 | 538.536 | 231.809 | 228.523 | **228.366** |

8 ワーカーで従来の C++ 併用版に対し、300 試行の Fortran は 2.29 倍、1,000 試行の Rust は 2.36 倍。
300 試行の四分位範囲は Fortran 71.06–72.71 ms、C++ 69.16–75.68 ms、Rust 70.95–74.93 ms。
1,000 試行でも Rust 225.34–239.93 ms と Fortran 225.03–231.58 ms は重なる。
この環境では新しい3実装は僅差で、言語単独で一律の優劣を決められない。
[全計測の順序と実時間](beam184f_timings.csv)を参照。

## 何を比較したか

- `numpy` は NumPy/SciPy のバッチ計算、`auto` は既存の C++ による較正・格子化・IFFT と NumPy による後処理。比較時は従来の C++ 実行を確認し、フォールバックした場合は計測を中止する。
- 新しい3実装は `kernel.cpp`、`kernel.f90`、`kernel.rs` で複素雑音の加算、ON 補間と較正、格子への加算、開口面の振幅・位相、分岐補正、傾斜除去、鏡面誤差への換算を倍精度で行う。共通の `driver.cpp` が OpenMP で試行を分配し、重複セルの平均、欠損補間、FFTW の逆変換、RMS を担当する。
- NumPy の乱数列、ON の unwrap、擬似逆行列と最終集計は共通。新実装では3ワーカー以上かつ複数バッチのとき、1ワーカーが次の乱数と ON 値を先に準備する。CSV の native_ms は新実装で共有ライブラリを呼び出した時間の合計。先読みと重複するため total_ms には加算しない。
- 実装ごとに計測前に同じ試行数で出力を検証し、各ラウンドで計測順をシャッフルした。NumPy 版と14配列を比較し、全条件で分岐変更頻度が完全に一致した。2領域の試行別 RMS の最大絶対差は 4.45 × 10⁻¹⁶ mm 未満、全画素・全試行の鏡面誤差の最大絶対差は 1.35 × 10⁻¹¹ mm 未満。
- 実行環境は Core i9-12900K、WSL Ubuntu 24.04、Python 3.12.3、NumPy 1.26.4、SciPy 1.11.4、GCC/GFortran 13.3、rustc 1.90。CPU の負荷とライブラリの版によって順位は変わり得る。

## 再計測とテスト

最初の実行例の inputs.npz を使用する。乱数を毎回生成し、各試行で ON 値を再推定する。
必要なコンパイラだけが入っている環境では `make -C mc_native cpp` と `--backends numpy auto cpp` のように比較を絞れる。

```bash
make -C mc_native all
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMP_WAIT_POLICY=PASSIVE OMP_DYNAMIC=false
data=results/184F-300/monte_carlo/inputs.npz
for params in "300 1 11" "300 4 21" "300 8 17" "1000 4 11" "1000 8 11"; do
    set -- $params
    python3 -m mc_native.benchmark "$data" --trials "$1" --workers "$2" --repeat "$3" \
        --seed 42 --json "bench-$1-$2.json"
done
python3 -m unittest discover -s tests -p 'test_*mc*.py'
```
