"""
Holography.py — 開口面ホログラフィ解析（通常表示／極座標表示）。

実行例:
  python Holography.py --input I26184Y/beam.txt --output I26184Y/output
  python Holography.py --in I26184Y/beam.txt --out I26184Y/output \
      --slice-beam --slice-aperture
  python Holography.py --input beam.txt --output output --polar
  python Holography.py --input beam.txt --output output --beam
  python Holography.py --input beam.txt --output output --scan-width 57
  python Holography.py --input beam.txt --output output --on-phase-linear-fit

--input / --in と --output / --out は必須。
入力は beam.txt（または beam_test.txt）のファイルパス、出力は保存先
ディレクトリを指定する。詳細は python Holography.py -h を参照。

--polar を付けた場合は、通常の解析・図に加え、output/polar/ に
開口面の円形極座標図、角度×半径展開図、再表示用NPZを保存する。
極座標表示は見やすさのための座標変換であり、鏡面RMSは元の直交格子で計算する。
"""

# --- 極座標表示の設定 ---
# コマンドラインの --polar により有効化される。
GENERATE_POLAR_MAPS = False
POLAR_R_MAX_M = None       # None: 選択したアンテナ半径(D/2)。20.0等も指定可
POLAR_DR_M = 0.1           # 半径方向の表示刻み[m]（観測分解能とは別）
POLAR_N_THETA = 720        # 角度方向の分割数（720なら0.5度刻み）
POLAR_PHASE_AMP_MIN = 0.0 # 位相表示の振幅閾値/元開口面ピーク（0.1なら10%）
SAVE_POLAR_NPZ = True

import os
import sys
import argparse
import atexit
import shlex
import json
from holography_mc import (calibrate_amplitude, calibrate_phase, grid_layout, regular_grid_axis, average_grid, aperture_from_beam,
                           correct_aperture_phase, remove_phase_tilt, noise_sigmas, zero_fill_mask, run_monte_carlo,
                           noisy_grids, quadrature_sigma, slice_noise_errors)
import errno
import tempfile
from io import BytesIO
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # 画面表示なし（ファイル出力専用）
import matplotlib.pyplot as plt

# 論文・スライドで縮小しても読みやすい文字サイズを全図へ適用。
plt.rcParams.update({
    "font.size": 16,
    "axes.labelsize": 18,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "legend.fontsize": 14,
    "figure.titlesize": 18,
    "axes.titlesize": 18,
})
from matplotlib.ticker import MultipleLocator, MaxNLocator
from matplotlib.dates import DateFormatter
from holography_slice_report import SliceSection, save_slice_report
from holography_diagnostics import (direction_comparison, on_diagnostics,
                                    row_diagnostics, rms_sensitivity, tilt_diagnostics, pointing_consistency,
                                    zernike_astigmatism_diagnostics, zernike_beam_diagnostics)
from mpl_toolkits.axes_grid1 import make_axes_locatable
from datetime import datetime, timedelta
from scipy.optimize import curve_fit
from scipy.signal import find_peaks
from scipy.special import j1
from scipy.interpolate import griddata

# ==========================================
# 🔧 変更履歴
# 2026-08-27: 
# - ルッツの式（Ruze's equation）を用いて、評価円環で算出したRMSから
#   6.5GHz～12.5GHzにおける表面効率（η）を計算・プロットする機能を追加。
# ==========================================

# ==========================================
# 🔧 ユーザー設定パラメータ
# ==========================================
# 処理に使用するAz/Elのオフセット範囲（±何分角以内か）。制限しない場合は None にする
OFFSET_LIMIT_ARCMIN = None

# PRD由来の補正済み座標をbeam.txtから直接読むため、SKDとの時刻合わせは行わない。

# --- 空間ズレ（分角）補正 ---
AUTO_SPACE_ALIGN = False  # --center-on-peak 指定時のみ有効
MANUAL_AZ_OFFSET_ARCMIN = 0.0
MANUAL_EL_OFFSET_ARCMIN = 0.0

# 偶数スキャン専用のAzオフセット量 [arcmin]
EVEN_SCAN_AZ_OFFSET_ARCMIN = 0.0
# El走査で偶数列にだけ適用する任意の手動補正 [arcmin]
EVEN_SCAN_EL_OFFSET_ARCMIN = 0.0

# スライスグラフ（Az vs Amp/Phase）を生成するかどうか
GENERATE_SLICES = True
GENERATE_SLICES = False

# 開口面位相の全スライスプロットを生成するかどうか
GENERATE_APERTURE_SLICES = True
GENERATE_APERTURE_SLICES = False

# dBスケールビームパターンの表示下限（例: -30.0）
DB_MIN = -45.0

# ビームパターンのズーム画像の一辺の幅 [分角]。Noneにすると出力しない
ZOOM_SIZE_ARCMIN = 50.0  # 50' x 50'

# SNR閾値：beam_10.txt の SNR 列を使い、この値以下のデータ点はSNフィルタ済みビームマップに表示しない
SNR_THRESHOLD = 7.0

# 鏡面誤差として許容する最大値（これを超える部分はブロッキング等とみなしRMSから除外）
SURFACE_ERR_THRESHOLD_MM = 3.0 

# 副鏡ブロッキングとして除外する中心の正方形サイズ（メートル）
CENTER_BLOCK_SIZE_M = 3.0

# 鏡面誤差 RMS を求める開口面の円環 [m]
SURFACE_RMS_RADIUS_MIN_M = 2.0
SURFACE_RMS_RADIUS_MAX_M = 12.0

# 開口面・鏡面のXYマップで共通に使う主目盛り間隔 [m]
APERTURE_TICK_STEP_M = 10.0

# 観測コード（ディレクトリ名）
OBS_CODE = "I26149Y"

# ピークから何arcmin以上離れたデータを「背景（ベースライン）」とみなすか
BASELINE_EXCLUDE_ARCMIN = 40.0

# ガウシアンフィッティングに使用するメインビームの下限(dB)
GAUSS_FIT_CUTOFF_DB = -5.0

# 二次元ガウスによるメインビーム中心・形状の評価範囲 [arcmin]
BEAM_FIT_RADIUS_ARCMIN = 8.0
# SNR_THRESHOLD 以上のセルに限定したい場合は True
BEAM_FIT_USE_SNR_MASK = False

# =========================
# コマンドライン引数
# =========================
def parse_on_exclusion_time(value):
    """入力Epochと同じDOY表記、または年月日表記の時刻を読む。"""
    for fmt in ("%Y/%j %H:%M:%S.%f", "%Y/%j %H:%M:%S",
                "%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
        try:
            return pd.Timestamp(datetime.strptime(value, fmt))
        except ValueError:
            pass
    raise argparse.ArgumentTypeError(
        '時刻は "2026/184 08:26:01.000" または "2026-07-03 08:26:01" の形式で指定してください。')


parser = argparse.ArgumentParser(
    prog=os.path.basename(sys.argv[0]),
    description=(
        "beam.txt を入力として電波ホログラフィ解析を行い、ビーム・開口面・"
        "鏡面誤差・Ruze効率の図を出力します。"
    ),
    epilog=(
        "例:\n"
        "  python Holography.py --input I26184Y/beam.txt --output I26184Y/output\n"
        "  python Holography.py --in I26184Y/beam.txt --out I26184Y/output "
        "--slice-beam --slice-aperture\n"
        "  python Holography.py --in beam.txt --out output --slice-aperture --slice-range 20\n"
        "  python Holography.py --input beam.txt --output output --db-min -35 "
        "--zoom-size 30 --center-block-size 2.9\n"
        "  python Holography.py --input beam.txt --output output --scan-width 57\n"
        "  python Holography.py --input beam.txt --output output --antenna 34\n"
        "  python Holography.py --input beam.txt --output output --center-on-peak\n"
        "  python Holography.py --input beam.txt --output output --on-phase-linear-fit\n"
        "  python Holography.py --input beam.txt --output output --on-amp-min 0.4\n\n"
        "  python Holography.py --in beam.txt --out output --mc-trials 300 --mc-seed 42\n"
        "  python Holography.py --in beam.txt --out output --antenna 32 --slice-aperture-amp\n\n"
        "--input と --output は必須です。\n"
        "各図をPNGとPDFで保存します。PDFはoutput/pdf/以下にまとめます。\n"
        "解析中のターミナル出力はoutput/Holography.logにも保存します（実行ごとに追記）。"
    ),
    formatter_class=argparse.RawTextHelpFormatter,
)
parser.add_argument(
    "--input", "--in", dest="input_file", required=True, metavar="FILE",
    help="入力する beam.txt（または beam_test.txt）のファイルパス。",
)
parser.add_argument(
    "--output", "--out", dest="output_dir", required=True, metavar="DIR",
    help="図・解析結果を保存する出力ディレクトリ。",
)
parser.add_argument(
    "--antenna", type=int, choices=(32, 34), default=32,
    help="測定アンテナの直径 [m]（既定: 32）。34 mでは入力Phaseの符号を反転してから解析する。\n"
         "位相傾斜のフィットは32 mで半径2–14 m、34 mで2–15 m。",
)
parser.add_argument(
    "--center-on-peak", action="store_true",
    help="較正用の停止ONを除いたoffsetビームマップの実測セル最大振幅を原点に移し、移動量を表示する。既定は入力座標のまま解析・作図する。",
)
parser.add_argument(
    "--polar", action="store_true",
    help="開口面の極座標表示を追加して output/polar/ 以下に保存する。",
)
parser.add_argument(
    "--slice-beam", "--beam-slice", dest="slice_beam", action="store_true",
    help="Az・El両方向の断面を上段:振幅(dB)・下段:位相でslice/の方向別ディレクトリに出力する。\n"
         "全断面はpdf/slice_report.pdfにもまとめる。\n"
         "実測セルの格子平均を使用し、振幅は全測定点の最大値を0 dBとする。",
)
parser.add_argument("--scan-axis", choices=("az", "el"), default="az",
                    help="ビームの主走査軸（既定: az）。格子化と断面図にも使用。")
parser.add_argument(
    "--beam", action="store_true",
    help="横断座標=0 の主走査ビームを±20′・最大0 dBでプロットする。",
)
parser.add_argument(
    "--slice-aperture",
    action="store_true",
    help="開口面の全スライスとマップ＋XY断面図を出力する。全断面はpdf/slice_report.pdfにもまとめる。\n"
         "個別スライスの振幅は各断面の最大値、\n"
         "マップ＋断面図は開口面全体の最大値を0 dBとする。",
)
parser.add_argument(
    "--slice-range", type=float, default=None, metavar="M",
    help="開口面スライスの横軸表示範囲を±M [m]にする。例: --slice-aperture --slice-range 20。\n"
         "--slice-aperture指定時のみ有効。既定の表示範囲は±20 m。",
)
parser.add_argument(
    "--slice-aperture-amp", action="store_true",
    help="開口面振幅(dB)の全スライスと中心・開口半径の約半分の位置の断面比較を出力する。\n"
         "全断面はpdf/slice_report.pdfにもまとめる。\n"
         "各断面の規格化・平滑化は行わない。--slice-apertureにも含まれる。",
)
parser.add_argument("--beam-excess-db", type=float, default=8.0,
                    help="理論ビーム上限を超える異常判定のしきい値 [dB]（既定: 8）")
parser.add_argument("--beam-min-power-db", type=float, default=-25.0,
                    help="異常判定の対象とする観測パワーの下限 [dB]（既定: -25）")
parser.add_argument(
    "--db-factor", type=int, choices=(10, 20), default=20,
    help="振幅比のdB表示係数。20: 20 log10(A/Aref)（既定）、10: 10 log10(A/Aref)。\n"
         "10も電場振幅比に適用する表示であり、電力比への変換ではない。解析条件は変更しない。",
)
parser.add_argument(
    "--db-min", type=float, default=DB_MIN, metavar="DB",
    help=f"dB スケールの下限 [dB]（既定値: {DB_MIN:g}）。",
)
parser.add_argument(
    "--zoom-size", type=float, default=ZOOM_SIZE_ARCMIN, metavar="ARCMIN",
    help=f"ビームパターンのズーム幅 [arcmin]（既定値: {ZOOM_SIZE_ARCMIN:g}）。",
)
parser.add_argument(
    "--center-block-size", type=float, default=CENTER_BLOCK_SIZE_M, metavar="M",
    help=f"副鏡ブロッキングとして除外する中心正方形の一辺 [m]（既定値: {CENTER_BLOCK_SIZE_M:g}）。",
)
parser.add_argument(
    "--scan-width", type=float, default=None, metavar="ARCMIN",
    help="ビーム作成に使うAz/Elオフセットの半幅 [arcmin]。例: 57 はAz・Elとも±57′だけを使用する。",
)
parser.add_argument(
    "--on-length", type=float, default=10.0, metavar="SEC",
    help="停止ON点の積分時間 [s]（既定: 10）。中心座標かつLengthがこの時間と一致する点を停止ONと判定する。",
)
parser.add_argument(
    "--exclude-on-time", type=parse_on_exclusion_time, action="append", default=[], metavar="EPOCH",
    help='指定したEpochの点を位相補正の基準から除外する（複数回指定可）。\n'
         '例: --exclude-on-time "2026/184 08:26:01.000"\n'
         'beam.txtのEpochと同じ時刻系・積分開始時刻を指定する。データ自体は削除しない。',
)
parser.add_argument(
    "--on-amp-min", type=float, default=None, metavar="AMP",
    help="位相補正に使うON点の振幅下限（Amp >= AMP）。既定は振幅による選別なし。中心通過点にも適用する。",
)
parser.add_argument(
    "--exclude-center-crossings", dest="include_center_crossings", action="store_false", default=True,
    help="振幅・位相較正に中心通過点を使わず、中心座標かつLengthが --on-length と一致する停止ONだけを使う。"
         "既定は中心通過点も含める。",
)
parser.add_argument(
    "--on-phase-linear-fit", action="store_true",
    help="採用した全ON点位相を時刻に対して一本の直線で最小二乗近似し、\n"
         "その位相を全測定点から差し引く。未指定時はON点間を線形補間する。",
)
parser.add_argument(
    "--mc-trials", type=int, default=0, metavar="N",
    help="熱雑音のモンテカルロ試行回数（既定: 0=実行しない、実行時は2以上。例: 300）。\n"
         "ON線形補間ではLinux上でC++版を自動ビルド（g++、OpenMP、FFTW3）。利用できない場合はNumPy版。\n"
         "環境変数 HOLOGRAPHY_MC_WORKERS で並列数を指定（既定: 1000試行未満は4、1000試行以上は8、0でNumPy版）。",
)
parser.add_argument("--mc-backend", choices=("auto", "numpy", "cpp", "fortran", "rust"), default="auto",
                    help="autoは従来の自動選択。cpp, fortran, rustは事前ビルドした線形ON補間用。")
parser.add_argument("--mc-save-inputs", action="store_true",
                    help="MCの再計算と速度比較用に観測配列をmonte_carlo/inputs.npzへ保存。")
parser.add_argument(
    "--slice-error-trials", type=int, default=200, metavar="N",
    help="断面のSNR由来1σを求めるMC試行数（既定: 200、0で非表示）。鏡面RMSの --mc-trials とは独立。",
)
parser.add_argument(
    "--mc-seed", type=int, default=None, metavar="SEED",
    help="モンテカルロ乱数のシード（0以上の整数）。同じ入力・設定・シードで再現可能。",
)
parser.add_argument("--mc-snr-definition", choices=("mean-amplitude", "quadrature"),
                    default="mean-amplitude",
                    help="SNR分母の定義。既定mean-amplitudeはfrinZの平均雑音振幅: sigma=sqrt(2/pi)*Amp/SNR。quadratureは従来のsigma=Amp/SNR。")

parser.add_argument("--systematics", action="store_true", help="往復別、ON LOO、行周期性、RMS感度、非点収差、ビーム再現の全診断を実行する。")
parser.add_argument("--zernike-astigmatism", action="store_true",
                    help="非点収差（Noll Z5・Z6）を推定し、生の開口面位相からZ1–4とZ1–6で再現したビームを比較する。出力先はsystematics/。")
parser.add_argument("--meas-elevation", type=float, metavar="DEG",
                    help="非点収差診断に記録する観測仰角 [deg]（省略時は記録なし）。")
parser.add_argument("--compare-directions", action="store_true", help="増加・減少方向をそれぞれ独立に開口面再構成する。")
parser.add_argument("--on-loo", action="store_true", help="停止ONのleave-one-outと補間方式・間隔の比較を行う。")
parser.add_argument("--on-method", choices=("linear", "cubic", "pchip"), default="linear", help="ON振幅・位相の補間法。")
parser.add_argument("--on-stride", type=int, default=1, help="停止ONをN個おきに使用する（N>1で停止ONに限定）。")
parser.add_argument("--row-diagnostics", action="store_true", help="隣接走査行からの複素残差と行方向周期性を評価する。")
parser.add_argument("--rms-sensitivity", action="store_true", help="傾斜フィット、評価範囲、振幅マスク、重み、走査幅の感度を評価する。")
parser.add_argument("--support-mask", help="遮蔽領域をTrueとする開口面格子同形のboolean .npyファイル（RMS感度解析用）。")
parser.add_argument("--frequency-mhz", type=float, default=8448.0, help="観測中心周波数[MHz]（既定: 8448）。")

if len(sys.argv) == 1:
    parser.print_help()
    sys.exit(1)

args = parser.parse_args()
if args.on_stride < 1:
    parser.error("--on-stride は1以上にしてください。")
if args.on_phase_linear_fit and args.on_method != "linear":
    parser.error("--on-phase-linear-fit と非線形 --on-method は同時指定できません。")
if not np.isfinite(args.frequency_mhz) or args.frequency_mhz <= 0:
    parser.error("--frequency-mhz は有限の正の値にしてください。")
if args.meas_elevation is not None and not 0 <= args.meas_elevation <= 90:
    parser.error("--meas-elevation は0～90度の値にしてください。")

if args.mc_trials != 0 and args.mc_trials < 2:
    parser.error("--mc-trials は0（無効）または2以上にしてください。")
if not args.mc_trials and (args.mc_save_inputs or args.mc_backend != "auto"):
    parser.error("--mc-backend の指定または --mc-save-inputs には --mc-trials 2 以上が必要です。")
if args.mc_backend in ("cpp", "fortran", "rust"):
    if args.on_phase_linear_fit or args.on_method != "linear":
        parser.error("高速版はONの線形補間に対応しています。ほかの補正では --mc-backend auto を使用してください。")
    from mc_native import _load
    try:
        _load(args.mc_backend)
    except RuntimeError as exc:
        parser.error(str(exc))
if args.slice_error_trials != 0 and args.slice_error_trials < 2:
    parser.error("--slice-error-trials は0（無効）または2以上にしてください。")
if args.mc_seed is not None and args.mc_seed < 0:
    parser.error("--mc-seed は0以上にしてください。")

if args.on_amp_min is not None and (not np.isfinite(args.on_amp_min) or args.on_amp_min < 0):
    parser.error("--on-amp-min は有限の0以上の値にしてください。")
if not np.isfinite(args.on_length) or args.on_length <= 0:
    parser.error("--on-length は有限の正の値にしてください。")
if args.slice_aperture and args.slice_range is not None:
    if not np.isfinite(args.slice_range) or args.slice_range <= 0:
        parser.error("--slice-range は有限の正の値にしてください。")
if not np.isfinite(args.beam_excess_db) or args.beam_excess_db <= 0:
    parser.error("--beam-excess-db は有限の正の値にしてください。")
if not np.isfinite(args.beam_min_power_db) or args.beam_min_power_db > 0:
    parser.error("--beam-min-power-db は有限の 0 以下の値にしてください。")
if args.db_min >= 0:
    parser.error("--db-min は 0 未満にしてください。")
if args.zoom_size <= 0:
    parser.error("--zoom-size は正の値にしてください。")
if args.center_block_size <= 0:
    parser.error("--center-block-size は正の値にしてください。")
if args.scan_width is not None and args.scan_width <= 0:
    parser.error("--scan-width は正の値にしてください。")

AUTO_SPACE_ALIGN = args.center_on_peak
GENERATE_POLAR_MAPS = args.polar
GENERATE_SLICES = args.slice_beam
GENERATE_APERTURE_SLICES = args.slice_aperture
APERTURE_SLICE_RANGE_M = (20.0 if args.slice_range is None else args.slice_range) if args.slice_aperture else None
PLOT_BEAM_CUT = args.beam
ON_PHASE_LINEAR_FIT = args.on_phase_linear_fit
DB_FACTOR = args.db_factor
DB_MIN = args.db_min
ZOOM_SIZE_ARCMIN = args.zoom_size
CENTER_BLOCK_SIZE_M = args.center_block_size
OFFSET_LIMIT_ARCMIN = args.scan_width

# =========================
# ディレクトリ・基本設定
# =========================
BEAM_FILE = os.path.expanduser(args.input_file)
OUT_DIR = os.path.expanduser(args.output_dir)
BASE_DIR = os.path.dirname(os.path.abspath(BEAM_FILE))

SLICE_DIR = os.path.join(OUT_DIR, "slice")

os.makedirs(OUT_DIR, exist_ok=True)


def start_analysis_log(output_dir):
    """Keep console output and mirror stdout/stderr to an append-only run log."""
    log_path = os.path.abspath(os.path.join(output_dir, "Holography.log"))
    log_file = open(log_path, "a", encoding="utf-8", buffering=1)
    original_stdout, original_stderr = sys.stdout, sys.stderr

    class TeeStream:
        def __init__(self, console):
            self.console = console

        def write(self, text):
            self.console.write(text)
            log_file.write(text)
            log_file.flush()
            return len(text)

        def flush(self):
            self.console.flush()
            log_file.flush()

        def __getattr__(self, name):
            return getattr(self.console, name)

    stdout_tee, stderr_tee = TeeStream(original_stdout), TeeStream(original_stderr)
    # Header distinguishes repeated runs and records the options for comparison.
    log_file.write("\n" + "=" * 72 + "\n")
    log_file.write(f"Run started: {datetime.now().astimezone().isoformat(timespec='seconds')}\n")
    log_file.write(f"Working directory: {os.getcwd()}\n")
    log_file.write(f"Command: {shlex.join([sys.executable, *sys.argv])}\n")
    log_file.flush()
    sys.stdout, sys.stderr = stdout_tee, stderr_tee

    def close_log():
        # Restore streams before closing so interpreter shutdown can flush them.
        stdout_tee.flush()
        stderr_tee.flush()
        if sys.stdout is stdout_tee:
            sys.stdout = original_stdout
        if sys.stderr is stderr_tee:
            sys.stderr = original_stderr
        log_file.close()

    atexit.register(close_log)
    return log_path


ANALYSIS_LOG_PATH = start_analysis_log(OUT_DIR)
print(f"[INFO] 解析ログ: {ANALYSIS_LOG_PATH}")
if GENERATE_SLICES:
    os.makedirs(SLICE_DIR, exist_ok=True)

print(f"Input : {BEAM_FILE}")
print(f"Output: {OUT_DIR}")
print(f"[INFO] dB display: {DB_FACTOR} log10(amplitude / reference); amplitude ratio")
if GENERATE_POLAR_MAPS:
    print("Polar display: enabled (--polar)")
if GENERATE_SLICES:
    print("Beam slices: enabled (--slice-beam)")
if GENERATE_APERTURE_SLICES:
    print("Aperture slices: enabled (--slice-aperture)")
    if APERTURE_SLICE_RANGE_M is not None:
        print(f"Aperture slice range: ±{APERTURE_SLICE_RANGE_M:g} m (--slice-range)")
if OFFSET_LIMIT_ARCMIN is not None:
    print(f"Scan width: Az/El ±{OFFSET_LIMIT_ARCMIN:g} arcmin (--scan-width)")

c = 3e8
f = args.frequency_mhz * 1e6
print(f"Frequency: {args.frequency_mhz:g} MHz")
wavelength = c / f
D = float(args.antenna)
FIT_RADIUS_MIN = 2.0
FIT_RADIUS_MAX = D / 2 - 2.0
print(f"Antenna: {D:g} m (aperture radius: {D / 2:g} m)")
print(f"Phase tilt fit: radius {FIT_RADIUS_MIN:g}–{FIT_RADIUS_MAX:g} m")
print(f"Surface RMS: radius {SURFACE_RMS_RADIUS_MIN_M:g}–{SURFACE_RMS_RADIUS_MAX_M:g} m, "
      f"excluding central {CENTER_BLOCK_SIZE_M:g} × {CENTER_BLOCK_SIZE_M:g} m square")
print(f"Full-aperture Surface RMS: entire pixels inside radius {D / 2:g} m, "
      f"excluding boundary pixels and central {CENTER_BLOCK_SIZE_M:g} × {CENTER_BLOCK_SIZE_M:g} m square")
arcmin_to_rad = np.pi / (180 * 60)

# ==========================================
# 共通関数定義
# ==========================================
def save_figure_file(fig, path, image_format, **kwargs):
    """新規画像を保存してから置換し、置換不可なら別名の完成画像を残す。"""
    path = os.path.abspath(os.fspath(path))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with BytesIO() as buffer:
        fig.savefig(buffer, format=image_format, **kwargs)
        # 既存ファイルを直接開かない。作成したファイルと保存先は同じフォルダ。
        stem = os.path.splitext(os.path.basename(path))[0]
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix=stem + "_", suffix="." + image_format,
            dir=os.path.dirname(path), delete=False,
        ) as output:
            new_path = output.name
            try:
                output.write(buffer.getvalue())
                output.flush()
            except BaseException:
                output.close()
                os.unlink(new_path)
                raise

    try:
        os.replace(new_path, path)
    except OSError as exc:
        # Windows側のロックなどで置換できなくても、完成した画像は保存済み。
        # 原因は断定せず、失敗した操作と実際の保存先を表示する。
        if exc.errno in (errno.EINVAL, errno.EACCES, errno.EPERM, errno.EBUSY):
            print(f"[WARN] 既定名への置換に失敗しました: {path} ({exc})")
            print(f"[SAVED] 別名で保存しました: {new_path}")
            return new_path
        # 容量不足など、想定外のエラーは握りつぶさない。
        print(f"[ERROR] 置換に失敗しました。生成済み画像: {new_path}")
        raise
    return path


def save_figure(fig, path, *, output_root=None, **kwargs):
    """PNGとPDFを保存する。PDF内にも元の相対フォルダ構成を保つ。"""
    # 図の説明はキャプションで行うため、全パネルのタイトルを保存前に除去。
    for ax in fig.axes:
        for loc in ("left", "center", "right"):
            ax.set_title("", loc=loc)
    if fig._suptitle is not None:
        fig._suptitle.set_text("")
    path = os.path.abspath(os.fspath(path))
    output_root = OUT_DIR if output_root is None else output_root
    relative_path = os.path.relpath(path, os.path.abspath(output_root))
    pdf_path = os.path.join(output_root, "pdf", os.path.splitext(relative_path)[0] + ".pdf")
    png_path = save_figure_file(fig, path, "png", **kwargs)
    save_figure_file(fig, pdf_path, "pdf", **kwargs)
    return png_path


def format_aperture_axes(ax):
    """XYマップの縦横の縮尺と主目盛り間隔をそろえる。"""
    ax.set_aspect("equal", adjustable="box")
    ax.xaxis.set_major_locator(MultipleLocator(APERTURE_TICK_STEP_M))
    ax.yaxis.set_major_locator(MultipleLocator(APERTURE_TICK_STEP_M))


def amplitude_to_db(amplitude, reference, factor=None):
    """Convert an amplitude ratio for display; this does not square the field."""
    coefficient = DB_FACTOR if factor is None else factor
    with np.errstate(divide="ignore", invalid="ignore"):
        return coefficient * np.log10(np.asarray(amplitude) / reference)


def format_field_slice_figure(fig, axes, db_min):
    """Use identical vertical scales and panel heights for beam/aperture cuts."""
    panels = np.asarray(axes).reshape(2, -1)
    for ax in panels[0]:
        ax.set_ylabel("Amplitude [dB]")
        ax.set_ylim(db_min, 2.0)
        ax.yaxis.set_major_locator(MultipleLocator(10))
    for ax in panels[1]:
        ax.set_ylim(-180, 180)
        ax.yaxis.set_major_locator(MultipleLocator(100))
    # Fixed margins keep both rows equally tall across one/two-column figures.
    fig.subplots_adjust(left=0.155 if panels.shape[1] == 1 else 0.08,
                        right=0.97, bottom=0.13, top=0.965,
                        hspace=0.10, wspace=0.32)


def draw_aperture_radius_lines(ax, diameter, fixed_coordinate=0.0, *, vertical_profile=False):
    """Mark where the slice crosses the aperture and illumination circles."""
    draw_line = ax.axhline if vertical_profile else ax.axvline
    aperture_radius = diameter / 2
    for radius, style, width in ((aperture_radius, "-", 1.6),
                                 (0.9 * aperture_radius, (0, (4, 3)), 1.4)):
        if abs(fixed_coordinate) > radius:
            continue
        edge = np.sqrt(radius**2 - fixed_coordinate**2)
        for position in (-edge, edge) if edge > 0 else (0.0,):
            draw_line(position, color="black", linestyle=style, linewidth=width, zorder=2)


def shade_aperture_slice_center(ax, fixed_coordinate, center_size=3.0):
    """Shade the central 3 m-wide square (each coordinate within +/-1.5 m)."""
    half_width = center_size / 2
    if abs(fixed_coordinate) <= half_width:
        ax.axvspan(-half_width, half_width, color="0.85", zorder=0)


def slice_error_cut(errors, index, along_rows):
    if errors is None:
        return None, None
    return tuple(values[index, :] if along_rows else values[:, index] for values in errors)


def plot_slice_errorbars(ax, coordinates, values, errors, *, wrapped=False, vertical=False):
    if errors is None:
        return
    valid = np.isfinite(values) & np.isfinite(errors) & (errors > 0)
    if not np.any(valid):
        return
    coordinates, values, errors = coordinates[valid], values[valid], errors[valid]
    style = {"colors": "#426d87", "linewidth": 0.9, "alpha": 0.8, "zorder": 1.8}
    lines = ax.hlines if vertical else ax.vlines
    if wrapped:
        errors = np.minimum(errors, 180)
        lower, upper = values - errors, values + errors
        lines(coordinates, np.maximum(lower, -180), np.minimum(upper, 180), **style)
        below, above = lower < -180, upper > 180
        lines(coordinates[below], lower[below] + 360, 180, **style)
        lines(coordinates[above], -180, upper[above] - 360, **style)
    else:
        lines(coordinates, values - errors, values + errors, **style)


def draw_aperture_slice(axes, coord, linear, phase, fixed_coord, axis_name, diameter, db_min, slice_range,
                        errors=(None, None)):
    finite = linear[np.isfinite(linear)]
    reference = np.max(finite) if finite.size else np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        amplitude_db = amplitude_to_db(linear, reference)
    axes[0].plot(coord, np.where(np.isfinite(amplitude_db), amplitude_db, np.nan),
                 "o-", color="black", markersize=3, linewidth=1.2)
    plot_slice_errorbars(axes[0], coord, amplitude_db, errors[0])
    axes[0].set_ylabel("Amplitude [dB]")
    axes[0].set_ylim(db_min, 2)
    axes[0].yaxis.set_major_locator(MultipleLocator(10))
    axes[1].plot(coord, phase, "o-", color="black", markersize=3, linewidth=1.2)
    plot_slice_errorbars(axes[1], coord, phase, errors[1])
    axes[1].axhline(0, color="black", linewidth=0.8, linestyle="--")
    axes[1].set_xlabel(f"{axis_name.lower()} [m]")
    axes[1].set_ylabel("Phase [deg]")
    axes[1].set_ylim(-180, 180)
    axes[1].yaxis.set_major_locator(MultipleLocator(100))
    for ax in axes:
        shade_aperture_slice_center(ax, fixed_coord)
        draw_aperture_radius_lines(ax, diameter, fixed_coord)
        limit = 20.0 if slice_range is None else slice_range
        ax.set_xlim(-limit, limit)
        ax.grid(True, linestyle="--", alpha=0.5)


def save_aperture_amplitude_slices(x_axis, y_axis, field, diameter, center_size,
                                   output_dir, db_min, phase_degrees, slice_range=20.0, errors=None):
    """Plot amplitude above corrected phase on the native grid."""
    amplitude = np.abs(field)
    def normalize_slice(linear):
        finite = linear[np.isfinite(linear)]
        reference = float(np.max(finite)) if finite.size else np.nan
        if not np.isfinite(reference) or reference <= 0:
            return np.full(linear.shape, np.nan), reference
        with np.errstate(divide="ignore", invalid="ignore"):
            return amplitude_to_db(linear, reference), reference

    radius = diameter / 2
    root = os.path.join(output_dir, "aperture_amplitude_slice")
    os.makedirs(root, exist_ok=True)
    records = []

    def draw(ax, coord, values, fixed):
        # Show original samples, including blockage and points outside the rim.
        # NaN gaps stay gaps. Display limits never clip the saved numerical data.
        ax.plot(coord, np.where(np.isfinite(values), values, np.nan),
                "o-", color="black", markersize=3, linewidth=1.2)
        shade_aperture_slice_center(ax, fixed)
        draw_aperture_radius_lines(ax, diameter, fixed)
        limit = 20.0 if slice_range is None else slice_range
        ax.set_xlim(-limit, limit)
        ax.set_ylim(db_min, 2)
        ax.set_ylabel("Amplitude [dB]")
        ax.grid(True, alpha=0.25)

    for axis_name, coord, fixed_axis in (("X", x_axis, y_axis), ("Y", y_axis, x_axis)):
        fixed_name = "Y" if axis_name == "X" else "X"
        directory = os.path.join(root, f"along_{axis_name}_fixed_{fixed_name}")
        os.makedirs(directory, exist_ok=True)
        selected = [i for i, fixed in enumerate(fixed_axis) if abs(fixed) < radius]
        for counter, index in enumerate(selected, 1):
            fixed = fixed_axis[index]
            linear = amplitude[index, :] if axis_name == "X" else amplitude[:, index]
            values, reference = normalize_slice(linear)
            phase = phase_degrees[index, :] if axis_name == "X" else phase_degrees[:, index]
            fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
            amplitude_error, phase_error = slice_error_cut(errors, index, axis_name == "X")
            draw(axes[0], coord, values, fixed)
            plot_slice_errorbars(axes[0], coord, values, amplitude_error)
            axes[1].plot(coord, phase, "o-", color="black", markersize=3, linewidth=1.2)
            plot_slice_errorbars(axes[1], coord, phase, phase_error)
            shade_aperture_slice_center(axes[1], fixed)
            draw_aperture_radius_lines(axes[1], diameter, fixed)
            axes[1].axhline(0, color="black", linestyle="--", linewidth=0.8)
            axes[1].set(ylabel="Phase [deg]", ylim=(-180, 180),
                        xlabel=f"{axis_name.lower()} [m]")
            axes[1].grid(True, alpha=0.25)
            format_field_slice_figure(fig, axes, db_min)
            filename = f"slice_{fixed_name}{index:02d}_{fixed:+.2f}m.png".replace("+", "p").replace("-", "m")
            save_figure(fig, os.path.join(directory, filename), dpi=150)
            plt.close(fig)
            records.append(pd.DataFrame({
                "slice_axis": axis_name, "fixed_coordinate_m": fixed,
                "coordinate_m": coord, "radius_m": np.hypot(coord, fixed),
                "amplitude": linear, "amplitude_db": values, "phase_deg": phase,
                "reference_amplitude": reference, "db_factor": DB_FACTOR,
                "amplitude_db_sigma": np.nan if amplitude_error is None else amplitude_error,
                "phase_deg_sigma": np.nan if phase_error is None else phase_error}))
            if counter == len(selected) or counter % 10 == 0:
                print(f"[INFO] 開口面振幅断面 {axis_name}: {counter}/{len(selected)}", flush=True)
    pd.concat(records, ignore_index=True).to_csv(os.path.join(root, "slices.csv"), index=False)

    # Use the same per-slice normalization for summary and individual plots.
    for name, target in (("center", 0.0), ("offset", radius / 2)):
        iy = int(np.argmin(np.abs(y_axis - target)))
        ix = int(np.argmin(np.abs(x_axis - target)))
        fig, axes = plt.subplots(2, 2, figsize=(16, 7), sharex="col", sharey="row")
        x_values, _ = normalize_slice(amplitude[iy, :])
        y_values, _ = normalize_slice(amplitude[:, ix])
        draw(axes[0, 0], x_axis, x_values, y_axis[iy])
        draw(axes[0, 1], y_axis, y_values, x_axis[ix])
        x_errors = slice_error_cut(errors, iy, True)
        y_errors = slice_error_cut(errors, ix, False)
        plot_slice_errorbars(axes[0, 0], x_axis, x_values, x_errors[0])
        plot_slice_errorbars(axes[0, 1], y_axis, y_values, y_errors[0])
        for ax, coord, phase, fixed, label, phase_error in (
            (axes[1, 0], x_axis, phase_degrees[iy, :], y_axis[iy], "x [m]", x_errors[1]),
            (axes[1, 1], y_axis, phase_degrees[:, ix], x_axis[ix], "y [m]", y_errors[1]),
        ):
            ax.plot(coord, phase, "o-", color="black", markersize=3, linewidth=1.2)
            plot_slice_errorbars(ax, coord, phase, phase_error)
            shade_aperture_slice_center(ax, fixed)
            draw_aperture_radius_lines(ax, diameter, fixed)
            ax.set(xlabel=label, ylabel="Phase [deg]", ylim=(-180, 180))
            ax.grid(True, alpha=0.25)
        format_field_slice_figure(fig, axes, db_min)
        path = os.path.join(root, f"aperture_amplitude_db_{name}.png")
        save_figure(fig, path, dpi=150)
        plt.close(fig)
        print(f"[INFO] 振幅断面 {name}: 左 y={y_axis[iy]:+.4f} m、右 x={x_axis[ix]:+.4f} m: {path}")
    print("[INFO] 開口面振幅断面: 各断面の最大振幅を0 dBに規格化、"
          f"格子間隔 dx={abs(x_axis[1]-x_axis[0]):.4g} m, dy={abs(y_axis[1]-y_axis[0]):.4g} m。"
          "各断面の基準振幅はslices.csvに保存。追加補間・平滑化なし。")


def save_aperture_map_slices(x_axis, y_axis, field, phase_degrees,
                             diameter, output_dir, db_min, slice_range=20.0, errors=None):
    """Place y cuts to the left and x cuts below matching aperture maps.

    All amplitude panels share the full-field peak as their reference.
    Phase panels show the same wrapped, tilt-corrected phase as the map.
    Cuts use the nearest native-grid row/column without interpolation.
    """
    limit = 20.0 if slice_range is None else slice_range
    ix = int(np.argmin(np.abs(x_axis)))
    iy = int(np.argmin(np.abs(y_axis)))
    amplitude = np.abs(field)
    reference = np.nanmax(amplitude)
    amplitude_db = amplitude_to_db(amplitude, reference)
    phase_wrapped = np.rad2deg(np.angle(np.exp(1j * np.deg2rad(phase_degrees))))
    dx = abs(x_axis[1] - x_axis[0])
    dy = abs(y_axis[1] - y_axis[0])
    extent = [x_axis.min() - dx/2, x_axis.max() + dx/2,
              y_axis.min() - dy/2, y_axis.max() + dy/2]
    # Physical dimensions keep the map square and coordinate axes aligned.
    width, height, side = 19.6, 8.0, 4.4
    fig = plt.figure(figsize=(width, height))
    def add_axes(left, bottom, panel_width, panel_height):
        return fig.add_axes([left/width, bottom/height,
                             panel_width/width, panel_height/height])
    x_errors = slice_error_cut(errors, iy, True)
    y_errors = slice_error_cut(errors, ix, False)
    for offset, values, cmap, lower, upper, label, title, error_index in (
        (0.0, amplitude_db, "inferno", db_min, 0, "Amplitude [dB]", "Amplitude", 0),
        (9.8, phase_wrapped, "twilight", -180, 180, "Phase [deg]", "Phase (tilt removed)", 1),
    ):
        left, bottom = offset + 3.1, 2.8
        ax_map = add_axes(left, bottom, side, side)
        ax_y = add_axes(offset + 1.0, bottom, 1.2, side)
        ax_x = add_axes(left, 0.8, side, 1.2)
        ax_color = add_axes(left + side + 0.15, bottom, 0.18, side)
        im = ax_map.imshow(values, extent=extent, origin="lower",
                           cmap=cmap, vmin=lower, vmax=upper,
                           interpolation="nearest", aspect="equal")
        fig.colorbar(im, cax=ax_color, label=label)
        ax_map.add_patch(plt.Circle((0, 0), diameter/2, fill=False,
                                   color="black", linestyle="-", linewidth=1.2))
        ax_map.axvline(x_axis[ix], color="black", linestyle=":", linewidth=0.8)
        ax_map.axhline(y_axis[iy], color="black", linestyle=":", linewidth=0.8)
        ax_map.set(xlim=(-limit, limit), ylim=(-limit, limit),
                   xlabel="x [m]", ylabel="y [m]", title=title)
        ax_y.plot(values[:, ix], y_axis, "o-", color="black",
                  markersize=3, linewidth=1.0)
        ax_x.plot(x_axis, values[iy, :], "o-", color="black",
                  markersize=3, linewidth=1.0)
        plot_slice_errorbars(ax_y, y_axis, values[:, ix], y_errors[error_index],
                             wrapped=error_index == 1, vertical=True)
        plot_slice_errorbars(ax_x, x_axis, values[iy, :], x_errors[error_index], wrapped=error_index == 1)
        ax_y.set(ylim=(-limit, limit), xlim=(lower, upper),
                 xlabel=label, ylabel="y [m]")
        ax_x.set(xlim=(-limit, limit), ylim=(lower, upper),
                 xlabel="x [m]", ylabel=label)
        # Apply the same reference lines as the standalone cuts, transposed
        # for the y profile so all its labels remain upright.
        draw_aperture_radius_lines(ax_x, diameter, y_axis[iy])
        shade_aperture_slice_center(ax_x, y_axis[iy])
        draw_aperture_radius_lines(ax_y, diameter, x_axis[ix], vertical_profile=True)
        if abs(x_axis[ix]) <= 1.5:
            ax_y.axhspan(-1.5, 1.5, color="0.85", zorder=0)
        value_step = 10 if cmap == "inferno" else 100
        ax_y.xaxis.set_major_locator(MultipleLocator(20 if cmap == "inferno" else value_step))
        ax_y.xaxis.label.set_fontsize(14)
        ax_x.yaxis.label.set_fontsize(14)
        ax_x.yaxis.set_major_locator(MultipleLocator(value_step))
        ax_y.tick_params(axis="x", labelsize=12)
        ax_x.tick_params(axis="y", labelsize=12)
        for ax in (ax_map, ax_x):
            ax.xaxis.set_major_locator(MultipleLocator(10))
        for ax in (ax_map, ax_y):
            ax.yaxis.set_major_locator(MultipleLocator(10))
        for ax in (ax_y, ax_x):
            ax.grid(True, alpha=0.25)
    path = save_figure(fig, os.path.join(output_dir, "aperture_map_slices.png"), dpi=150)
    plt.close(fig)
    print(f"[INFO] 開口面マップ＋断面: {path}; "
          f"x={x_axis[ix]:+.4f} m, y={y_axis[iy]:+.4f} m; "
          f"振幅はマップ全体の最大値を基準、{DB_FACTOR} log10表示。")


def plot_db_phase_pair(amplitude_db, phase_deg, extent, path, *,
                       aperture_map=False, zoom_size=None, output_root=None):
    """Save fixed-size square maps; full and zoom figures share one layout."""
    width, height, side = 12.0, 5.5, 3.6
    bottom = 0.85
    fig = plt.figure(figsize=(width, height))
    # Dimensions are in inches, so tick labels cannot resize either map.
    axes = [fig.add_axes([left / width, bottom / height,
                          side / width, side / height])
            for left in (1.0, 7.0)]
    for ax, values, cmap, lower, upper, label in (
        (axes[0], amplitude_db, "inferno", DB_MIN, 0, "Amplitude [dB]"),
        (axes[1], phase_deg, "twilight", -180, 180, "Phase [deg]"),
    ):
        im = ax.imshow(values, extent=extent, origin="lower", aspect="equal",
                       cmap=cmap, vmin=lower, vmax=upper)
        if aperture_map:
            ax.set(xlabel="x [m]", ylabel="y [m]", xlim=(-20, 20), ylim=(-20, 20))
            format_aperture_axes(ax)
        else:
            ax.set(xlabel="Az offset [arcmin]", ylabel="El offset [arcmin]")
            if zoom_size is not None:
                half = zoom_size / 2.0
                ax.set_xlim(half, -half)
                ax.set_ylim(-half, half)
            else:
                ax.set_xlim(60, -60)
                ax.set_ylim(-60, 60)
                half = 60.0
        if not aperture_map:
            # Use one numerical interval for both angular axes. Automatic
            # locators otherwise choose different steps for horizontal labels.
            tick_values = MaxNLocator(nbins=7, steps=[1, 2, 5, 10]).tick_values(0, 2 * half)
            tick_step = tick_values[1] - tick_values[0]
            ax.xaxis.set_major_locator(MultipleLocator(tick_step))
            ax.yaxis.set_major_locator(MultipleLocator(tick_step))
        ax.set_box_aspect(1)
        pos = ax.get_position(original=True)
        cax = fig.add_axes([pos.x1 + 0.12 / width, bottom / height,
                            0.18 / width, side / height])
        ticks = (np.arange(np.ceil(DB_MIN / 10.0) * 10.0, 1.0, 10.0)
                 if cmap == "inferno" else np.arange(-180, 181, 60))
        fig.colorbar(im, cax=cax, label=label, ticks=ticks)
    save_figure(fig, path, dpi=150, output_root=output_root)
    if aperture_map:
        for ax in axes:
            ax.add_patch(plt.Circle((0, 0), D / 2, color="black", fill=False,
                                   linestyle="--", linewidth=1.5, alpha=0.7))
        circle_path = path.replace("_no_circle.png", ".png")
        save_figure(fig, circle_path, dpi=150, output_root=output_root)
    plt.close(fig)


def gaussian(x, a, x0, sigma, offset):
    return a * np.exp(-(x - x0)**2 / (2 * sigma**2)) + offset

def analyze_beam_width(x_data, y_data):
    peak_amp = np.max(y_data)
    with np.errstate(divide='ignore', invalid='ignore'):
        y_db = 20 * np.log10(y_data / peak_amp)

    valid_idx = y_db >= GAUSS_FIT_CUTOFF_DB
    
    # 1. ガウシアンフィット
    popt_gauss = None
    gauss_fit_x0 = 0.0
    beamwidth_3db_arcmin = 0.0
    if np.sum(valid_idx) > 3: 
        x_fit_g, y_fit_g = x_data[valid_idx], y_data[valid_idx]
        try:
            p0 = [max(y_fit_g) - min(y_fit_g), x_fit_g[np.argmax(y_fit_g)], 1.0, min(y_fit_g)]
            popt_gauss, _ = curve_fit(gaussian, x_fit_g, y_fit_g, p0=p0)
            gauss_fit_x0 = popt_gauss[1]
            beamwidth_3db_arcmin = 2.355 * abs(popt_gauss[2])
        except Exception:
            popt_gauss = None

    # 2. 4次関数フィット
    popt_poly = None
    poly_fit_x0 = 0.0
    fwhm_poly_arcmin = 0.0
    if np.sum(valid_idx) > 4: 
        x_fit_p, y_fit_p = x_data[valid_idx], y_data[valid_idx]
        try:
            popt_poly = np.polyfit(x_fit_p, y_fit_p, 4)
            p_q = np.poly1d(popt_poly)
            
            dp = p_q.deriv()
            real_roots = dp.roots[np.isreal(dp.roots)].real
            if len(real_roots) > 0:
                valid_roots = real_roots[(real_roots >= min(x_fit_p)) & (real_roots <= max(x_fit_p))]
                poly_fit_x0 = valid_roots[np.argmax(p_q(valid_roots))] if len(valid_roots) > 0 else real_roots[np.argmax(p_q(real_roots))]
                peak_y = p_q(poly_fit_x0)
                
                baseline = np.min(y_data)
                half_max = baseline + (peak_y - baseline) / 2.0
                
                roots_half = (p_q - half_max).roots
                real_roots_half = np.sort(roots_half[np.isreal(roots_half)].real)
                
                left_roots = real_roots_half[real_roots_half < poly_fit_x0]
                right_roots = real_roots_half[real_roots_half > poly_fit_x0]
                
                if len(left_roots) > 0 and len(right_roots) > 0:
                    fwhm_poly_arcmin = right_roots[0] - left_roots[-1]
                else:
                    popt_poly = None
        except Exception:
            popt_poly = None

    # 3. 直接補間 (RAW Data Interpolation)
    beamwidth_3db_direct = np.nan
    direct_center = np.nan
    try:
        peak_idx = np.argmax(y_db)
        idx_left = np.where(y_db[:peak_idx] <= -3.0)[0]
        idx_right = np.where(y_db[peak_idx:] <= -3.0)[0] + peak_idx
        
        if len(idx_left) > 0 and len(idx_right) > 0:
            x1, y1 = x_data[idx_left[-1]], y_db[idx_left[-1]]
            x2, y2 = x_data[idx_left[-1]+1], y_db[idx_left[-1]+1]
            x_left = x1 + (-3.0 - y1) * (x2 - x1) / (y2 - y1)
            
            x3, y3 = x_data[idx_right[0]-1], y_db[idx_right[0]-1]
            x4, y4 = x_data[idx_right[0]], y_db[idx_right[0]]
            x_right = x3 + (-3.0 - y3) * (x4 - x3) / (y4 - y3)
            
            beamwidth_3db_direct = x_right - x_left
            direct_center = (x_left + x_right) / 2.0
    except Exception:
        pass

    print(f"\n--- メインビーム解析結果 ---")
    if popt_poly is not None:
        print(f"📍 4次関数 : Center = {poly_fit_x0:+.2f} arcmin, FWHM = {fwhm_poly_arcmin:.3f} arcmin")
    if popt_gauss is not None:
        print(f"📍 ガウシアン: Center = {gauss_fit_x0:+.2f} arcmin, BW(-3dB) = {beamwidth_3db_arcmin:.3f} arcmin")
    if not np.isnan(beamwidth_3db_direct):
        print(f"📍 直接補間  : Center = {direct_center:+.2f} arcmin, BW(-3dB) = {beamwidth_3db_direct:.3f} arcmin (RAW Data Interpolation)")
    print("----------------------------\n")

    return {
        'gauss': {'popt': popt_gauss, 'fwhm': beamwidth_3db_arcmin} if popt_gauss is not None else None,
        'poly': {'poly1d': np.poly1d(popt_poly) if popt_poly is not None else None, 'fwhm': fwhm_poly_arcmin} if popt_poly is not None else None
    }

# =========================
# ファイル読み込み
# =========================
try:
    beam = pd.read_csv(BEAM_FILE, encoding="utf-8-sig")
except FileNotFoundError:
    raise FileNotFoundError(f"エラー: {BEAM_FILE} が見つかりません。")

beam.columns = beam.columns.str.strip()
# 積分スクリプト出力は既に各観測のONで較正されている。
integrated_beam = "Beam_State" in beam.columns
if integrated_beam:
    metadata = {"Beam_State", "Antenna_m", "Grid_Az_arcmin", "Grid_El_arcmin"}
    if not metadata.issubset(beam.columns) or beam.empty:
        raise ValueError("積分beamの較正・格子メタデータが不完全です。")
    if not beam["Beam_State"].eq("on_calibrated").all():
        raise ValueError("未知または混在したBeam_Stateです。")
    for name in metadata - {"Beam_State"}:
        values = pd.to_numeric(beam[name], errors="coerce").to_numpy()
        if not np.isfinite(values).all() or np.unique(values).size != 1 or values[0] <= 0:
            raise ValueError(f"積分beamの{name}が不正です。")
    if float(beam["Antenna_m"].iloc[0]) != args.antenna:
        raise ValueError("積分時のアンテナ径と --antenna が一致しません。")
    if args.mc_trials:
        raise ValueError("積分済みbeamは --mc-trials に未対応です。元の観測ごとのON較正誤差を保持していません。")
    if args.on_method != "linear" or args.on_stride != 1 or args.on_phase_linear_fit or args.on_amp_min is not None or args.exclude_on_time or not args.include_center_crossings:
        raise ValueError("積分済みbeamにはON選別・補正オプションを指定できません。積分時に指定してください。")
beam["Epoch"] = pd.to_datetime(beam["Epoch"], format="%Y/%j %H:%M:%S.%f", errors="coerce").fillna(
    pd.to_datetime(beam["Epoch"], format="%Y/%j %H:%M:%S", errors="coerce")
)
required_columns = {"Epoch", "Length", "Amp", "Phase", "SNR", "Az_Offset", "El_Offset"}
missing_columns = required_columns - set(beam.columns)
if missing_columns:
    raise ValueError(
        "エラー: beam.txtに必要な列がありません: "
        f"{', '.join(sorted(missing_columns))}\n"
        "group_up_txt_prd.pyで作成したbeam.txtを入力してください。"
    )
for column in ("Length", "Amp", "Phase", "SNR", "Az_Offset", "El_Offset"):
    beam[column] = pd.to_numeric(beam[column], errors="coerce")
for column in ("Az_Rate_arcmin_s", "El_Rate_arcmin_s"):
    if column in beam.columns:
        beam[column] = pd.to_numeric(beam[column], errors="coerce")
beam = beam.dropna(subset=["Epoch", "Length", "Amp", "Phase", "SNR", "Az_Offset", "El_Offset"])
if args.antenna == 34:
    # ON点も含む入力位相を反転してから複素ビーム・較正基準を構成する。
    beam["Phase"] = -beam["Phase"]
    print("[INFO] --antenna 34: 全測定点の入力Phaseを符号反転してから解析します（ON点を含む）。")
beam["E"] = beam["Amp"] * np.exp(1j * np.deg2rad(beam["Phase"]))

def stationary_cross_levels(df, scan_axis):
    """Return raster leg levels on the fixed coordinate, excluding turnarounds."""
    cross = "El" if scan_axis == "az" else "Az"
    rate = f"{cross}_Rate_arcmin_s"
    if rate in df.columns:
        stationary = df.loc[
            np.isclose(df[rate].to_numpy(), 0.0, atol=1e-8), cross
        ].to_numpy()
    else:
        stationary = df[cross].to_numpy()
    return np.unique(np.round(stationary, 6))


def estimate_scan_steps_from_beam(df, cross_levels, scan_axis):
    """Infer within-leg sample spacing and between-leg spacing independently."""
    primary = "Az" if scan_axis == "az" else "El"
    cross = "El" if scan_axis == "az" else "Az"
    samples = np.abs(np.diff(df[primary].to_numpy()))
    rate = f"{cross}_Rate_arcmin_s"
    if rate in df.columns:
        in_leg = np.isclose(df[rate].to_numpy(), 0.0, atol=1e-8)
        samples = samples[in_leg[:-1] & in_leg[1:]]
    # Nominal times for zero-filled rows can interleave with actual exposures.
    if np.any(zero_fill_mask(df["Amp"], df["SNR"], df["Length"])):
        samples = np.diff(np.unique(df[primary].to_numpy()))
    levels = np.abs(np.diff(cross_levels))
    def typical(values):
        valid = np.round(values[(values > 0.01) & (values < 20.0)], 3)
        if not len(valid):
            raise ValueError("走査間隔を推定できません。PRD座標と --scan-axis を確認してください。")
        unique, counts = np.unique(valid, return_counts=True)
        return unique[np.argmax(counts)]
    step_primary, step_cross = typical(samples), typical(levels)
    return (step_primary, step_cross) if scan_axis == "az" else (step_cross, step_primary)

beam = beam.sort_values("Epoch")
beam["Az"] = beam["Az_Offset"]
beam["El"] = beam["El_Offset"]
if integrated_beam:
    df = beam.copy()
    SCAN_STEP_AZ = float(beam["Grid_Az_arcmin"].iloc[0])
    SCAN_STEP_EL = float(beam["Grid_El_arcmin"].iloc[0])
    print(f"[INFO] 積分beam: ON較正済み、格子間隔 Az={SCAN_STEP_AZ:g}, El={SCAN_STEP_EL:g} arcmin")
else:
    cross_axis = "El" if args.scan_axis == "az" else "Az"
    cross_levels = stationary_cross_levels(beam, args.scan_axis)
    if len(cross_levels) < 2:
        raise ValueError(f"PRD座標から2本以上の一定{cross_axis}走査列を検出できませんでした。--scan-axis を確認してください。")
    # 折返し区間の横断座標を、最寄りの本走査列へ割り当てる。
    beam[f"{cross_axis}_PRD_continuous"] = beam[cross_axis]
    beam[cross_axis] = cross_levels[np.abs(beam[cross_axis].to_numpy()[:, None] - cross_levels).argmin(axis=1)]
    df = beam.copy()
    SCAN_STEP_AZ, SCAN_STEP_EL = estimate_scan_steps_from_beam(df, cross_levels, args.scan_axis)
    print(f"beam.txtのPRD補正済み座標から推定したスキャン間隔 -> Az: {SCAN_STEP_AZ} arcmin, El: {SCAN_STEP_EL} arcmin")
    print(f"[INFO] PRDの折返し中の{cross_axis}座標は、最寄りの本走査列へスナップして格子化します。")

# =========================
# 変数抽出 ＆ 空間ズレ補正 ＆ 位相補正
# =========================
E, Az, El, SNR = df["E"].values, df["Az"].values, df["El"].values, df["SNR"].values
input_times_sec = df["Epoch"].to_numpy(dtype="datetime64[ns]").astype(np.int64) / 1e9
times_sec = input_times_sec

def offset_map_peak(az, el, field, scan_mask, step_az, step_el):
    """Peak of observed complex-averaged raster cells, excluding stationary ON."""
    if not np.any(scan_mask):
        raise ValueError("ピーク位置を求めるoffset走査点がありません。")
    az, el, field = az[scan_mask], el[scan_mask], field[scan_mask]
    x_axis = regular_grid_axis(az, step_az)
    y_axis = regular_grid_axis(el, step_el)
    sums = np.zeros((len(y_axis), len(x_axis)), dtype=complex)
    counts = np.zeros(sums.shape, dtype=int)
    for x_value, y_value, value in zip(az, el, field):
        ix, iy = np.argmin(np.abs(x_axis - x_value)), np.argmin(np.abs(y_axis - y_value))
        sums[iy, ix] += value
        counts[iy, ix] += 1
    amplitude = np.full(sums.shape, np.nan)
    occupied = counts > 0
    amplitude[occupied] = np.abs(sums[occupied] / counts[occupied])
    iy, ix = np.unravel_index(np.nanargmax(amplitude), amplitude.shape)
    return x_axis[ix], y_axis[iy]


az_offset = MANUAL_AZ_OFFSET_ARCMIN
el_offset = MANUAL_EL_OFFSET_ARCMIN

Az_shifted = Az - az_offset
El_shifted = El - el_offset

cross_shifted = El_shifted if args.scan_axis == "az" else Az_shifted
_, cross_inverse = np.unique(np.round(cross_shifted, 2), return_inverse=True)
is_even_scan = (cross_inverse % 2 == 1)

if EVEN_SCAN_AZ_OFFSET_ARCMIN != 0.0:
    if args.scan_axis == "az":
        Az_shifted[is_even_scan] += EVEN_SCAN_AZ_OFFSET_ARCMIN
if args.scan_axis == "el" and EVEN_SCAN_EL_OFFSET_ARCMIN != 0.0:
    El_shifted[is_even_scan] += EVEN_SCAN_EL_OFFSET_ARCMIN

# 較正用ONは中心座標かつ指定した積分時間の点。
# 既定では中心通過点も含め、--exclude-center-crossings指定時は停止ONのみ。
zero_filled = zero_fill_mask(df["Amp"], df["SNR"], df["Length"])
if np.any(zero_filled):
    print(f"[INFO] ラグ補正範囲外のゼロ埋め: {zero_filled.sum()}点（較正対象外、MCでもゼロ固定）")
on_mask = ((Az == 0) & (El == 0)
           & np.isclose(df["Length"].to_numpy(), args.on_length,
                        rtol=0.0, atol=1e-6))
stationary_on_mask = on_mask.copy()
if args.include_center_crossings:
    on_mask = (Az == 0) & (El == 0) & ~zero_filled
on_amplitude_mask = np.ones(len(df), dtype=bool)
on_amplitude_label = "Amp閾値なし"
if args.on_amp_min is not None:
    on_amplitude_mask = df["Amp"].to_numpy() >= args.on_amp_min
    on_amplitude_label = f"Amp >= {args.on_amp_min:g}"
on_exclusion_mask = np.zeros(len(df), dtype=bool)
for excluded_time in dict.fromkeys(args.exclude_on_time):
    matches = (df["Epoch"] == excluded_time).to_numpy()
    candidates = matches & on_mask & on_amplitude_mask
    on_exclusion_mask |= matches
    if np.any(candidates):
        print(f"[INFO] 位相補正の基準から除外: {excluded_time} ({np.count_nonzero(candidates)}点)")
    else:
        print(f"[WARN] --exclude-on-time {excluded_time}: 該当する採用候補のON点がありません。")
on_selection_mask = on_mask & on_amplitude_mask & ~on_exclusion_mask
if integrated_beam:
    stationary_on_mask[:] = False
    on_selection_mask[:] = False
on_idx = np.flatnonzero(on_selection_mask)
if args.on_stride > 1:
    on_idx = on_idx[stationary_on_mask[on_idx]][::args.on_stride]
    print(f"[INFO] ON stride={args.on_stride}: {len(on_idx)} stationary ON points")
if not integrated_beam:
    print(f"[INFO] 較正用ON: 中心座標かつLength={args.on_length:g} s: "
          f"{np.count_nonzero(stationary_on_mask)}点、{on_amplitude_label} の停止ON候補 "
          f"{np.count_nonzero(stationary_on_mask & on_selection_mask)}点（時刻指定の除外後）")
    stationary_count = np.count_nonzero(stationary_on_mask[on_idx])
    print(f"[INFO] 振幅・位相較正に採用: 停止ON {stationary_count}点、"
          f"中心通過点 {len(on_idx) - stationary_count}点")
E_corr = E.copy()

# 通常解析とMCで同じON補正関数を使用する。
if integrated_beam:
    phase_reference, phase_slope = None, None
    amplitude_reference = np.ones(len(E))
    reference_label = "Already ON calibrated"
    print("[INFO] 各入力ファイルでON振幅・位相補正済みのため、再補正を省略します。")
else:
    E_corr, phase_reference, phase_slope = calibrate_phase(E, times_sec, on_idx, ON_PHASE_LINEAR_FIT, method=args.on_method)
    E_corr, amplitude_reference = calibrate_amplitude(E_corr, times_sec, on_idx, method=args.on_method)
    print(f"[INFO] ON amplitude normalization: {amplitude_reference.min():.6g} to {amplitude_reference.max():.6g}")
    reference_label = f"ON {args.on_method} interpolation (correction)"
    if phase_reference is not None and ON_PHASE_LINEAR_FIT:
        reference_label = "All ON points: linear fit (correction)"
        print(f"[INFO] {on_amplitude_label} のON点 {len(on_idx)} 点から位相を直線近似: "
              f"{np.rad2deg(phase_slope) * 3600:+.3f} deg/hour")
    if phase_reference is None:
        print(f"[WARN] 位相補正に使えるON点 ({on_amplitude_label}) が{len(on_idx)}点のため、補正しません。")
# MCは位相補正・座標範囲の選別前の全測定点から始める。
mc_input_field = E.copy() if args.mc_trials else None
mc_input_times = times_sec.copy() if args.mc_trials else None
measurement_indices = np.arange(len(E))

# 全測定点を薄い灰色で表示し、実際に位相補正に使ったONを黒い三角で重ねる。
# 白黒印刷でも、中心通過点と較正用ONをマーカーの形で区別できる。
# 補正に採用しなかった中心通過点やONは灰色のままとする。
time_axis = df["Epoch"].to_numpy()
amp_values = np.abs(E)
phase_values = np.rad2deg(np.angle(E))
plot_on_idx = on_idx if phase_reference is not None else np.array([], dtype=int)
fig, (ax_amp, ax_phase) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
ax_amp.scatter(time_axis[~zero_filled], amp_values[~zero_filled], s=3, c="0.65", alpha=0.45,
               rasterized=True, label="All measurements")
ax_amp.scatter(time_axis[plot_on_idx], amp_values[plot_on_idx], s=48,
               marker="^", facecolors="black", edgecolors="black", linewidths=1.0,
               zorder=3, label="ON used for phase correction")
ax_amp.plot(time_axis, amplitude_reference, color="black", linewidth=1.2, label="Unit reference (already calibrated)" if integrated_beam else "ON amplitude reference")
ax_amp.legend()
ax_amp.set_ylabel("ON-calibrated amplitude" if integrated_beam else "Raw amplitude")
ax_amp.grid(True, alpha=0.25)


ax_phase.scatter(time_axis[~zero_filled], phase_values[~zero_filled], s=3, c="0.65", alpha=0.45,
                 rasterized=True, label="All measurements")
ax_phase.scatter(time_axis[plot_on_idx], phase_values[plot_on_idx], s=48,
                 marker="^", facecolors="black", edgecolors="black", linewidths=1.0,
                 zorder=3, label="ON used for phase correction")
if phase_reference is not None:
    # 全測定点と同じ[-180, 180]表示へ折り返す。±180度の境界では
    # 線を切り、図に存在しない斜めのジャンプを描かない。
    reference_deg = np.rad2deg(np.angle(np.exp(1j * phase_reference)))
    reference_deg = reference_deg.copy()
    reference_deg[np.r_[False, np.abs(np.diff(reference_deg)) > 180]] = np.nan
    ax_phase.plot(time_axis, reference_deg, color="black", linestyle="-", linewidth=1.6,
                  label=reference_label)
ax_phase.set_ylim(-180, 180)
ax_phase.set_ylabel("ON-calibrated phase [deg]" if integrated_beam else "Raw phase [deg]")
ax_phase.set_xlabel("Time")
ax_phase.xaxis.set_major_formatter(DateFormatter("%H:%M:%S"))
ax_phase.grid(True, alpha=0.25)

fig.autofmt_xdate()
fig.tight_layout()
diagnostic_path = save_figure(
    fig, os.path.join(OUT_DIR, "phase_correction_diagnostic.png"), dpi=150)
plt.close(fig)
print(f"[INFO] ON位相補正の確認図: {diagnostic_path}")

# 位相較正にはONを使用するが、ビーム中心推定には停止ONを使用しない。
raster_mask = ~stationary_on_mask
if AUTO_SPACE_ALIGN:
    peak_az, peak_el = offset_map_peak(
        Az_shifted, El_shifted, E_corr, raster_mask, SCAN_STEP_AZ, SCAN_STEP_EL)
    Az_shifted = Az_shifted - peak_az
    El_shifted = El_shifted - peak_el
    az_offset += peak_az
    el_offset += peak_el
    print(f"[INFO] 移動前のoffsetビームマップのピーク: Az={az_offset:+.3f}', El={el_offset:+.3f}'")
    print("[INFO] --center-on-peak: 停止ONを除いた実測セルのピークを原点へ移動しました。")
print(f"[INFO] ビーム座標の移動量（移動後−移動前）: "
      f"Az={-az_offset:+.3f}' ({-az_offset*60:+.1f} arcsec), "
      f"El={-el_offset:+.3f}' ({-el_offset*60:+.1f} arcsec)")
print(f"[INFO] ビーム座標の総移動量: {np.hypot(az_offset, el_offset):.3f}' "
      f"({np.hypot(az_offset, el_offset)*60:.1f} arcsec)")

if OFFSET_LIMIT_ARCMIN is not None:
    limit_mask = (np.abs(Az_shifted) <= OFFSET_LIMIT_ARCMIN) & (np.abs(El_shifted) <= OFFSET_LIMIT_ARCMIN)
    measurement_indices = measurement_indices[limit_mask]
    raster_mask = raster_mask[limit_mask]
    Az, El, Az_shifted, El_shifted, E_corr, SNR, times_sec = Az[limit_mask], El[limit_mask], Az_shifted[limit_mask], El_shifted[limit_mask], E_corr[limit_mask], SNR[limit_mask], times_sec[limit_mask]

valid_scan_mask = np.ones(len(Az), dtype=bool)
is_center = (Az == 0) & (El == 0)

if AUTO_SPACE_ALIGN or np.any(is_center & zero_filled[measurement_indices]):
    # Keep all moving center crossings; never put stationary ON back into the map.
    valid_scan_mask = raster_mask.copy()
elif np.sum(is_center) > 1:
    valid_scan_mask[is_center] = False 
    for is_scan in [(El == 0) & (Az != 0), (Az == 0) & (El != 0)]:
        if np.sum(is_scan) > 0:
            valid_scan_mask[np.where(is_center)[0][np.argmin(np.abs(times_sec[np.where(is_center)[0]] - np.mean(times_sec[is_scan])))]] = True

measurement_indices = measurement_indices[valid_scan_mask]
Az_orig = Az[valid_scan_mask]
El_orig = El[valid_scan_mask]

Az = Az_shifted[valid_scan_mask]
El = El_shifted[valid_scan_mask]
E_corr = E_corr[valid_scan_mask]
SNR = SNR[valid_scan_mask]
times_sec = times_sec[valid_scan_mask]

# =========================
# El=0 ビームカット（--beam）
# =========================
if PLOT_BEAM_CUT:
    cut_main = Az_orig if args.scan_axis == "az" else El_orig
    cut_cross = El_orig if args.scan_axis == "az" else Az_orig
    main_label = args.scan_axis.title()
    cross_label = "El" if args.scan_axis == "az" else "Az"
    beam_cut_mask = np.isclose(cut_cross, 0.0, atol=1e-6) & (np.abs(cut_main) <= 20.0)
    if not np.any(beam_cut_mask):
        print(f"[WARN] --beam: {cross_label}=0 かつ {main_label} ±20′ 内のデータがないため、出力しません。")
    else:
        az_cut = cut_main[beam_cut_mask]
        amp_cut = np.abs(E_corr[beam_cut_mask])
        order = np.argsort(az_cut)
        az_cut, amp_cut = az_cut[order], amp_cut[order]
        peak_cut = np.max(amp_cut)
        if peak_cut <= 0:
            print("[WARN] --beam: 最大振幅が0のため、出力しません。")
        else:
            with np.errstate(divide="ignore"):
                amp_cut_db = amplitude_to_db(amp_cut, peak_cut)
            fig, ax = plt.subplots(figsize=(8, 4.5))
            ax.plot(az_cut, amp_cut_db, marker=".", markersize=3, linewidth=1.0)
            ax.set_xlim(-60.0, 60.0)
            ax.set_ylim(DB_MIN, 0.0)
            ax.set_xlabel(f"{main_label} offset [arcmin]")
            ax.set_ylabel("Amplitude [dB]")
            ax.set_title(f"Beam Cut at {cross_label} = 0")
            ax.grid(True, linestyle="--", alpha=0.5)
            fig.tight_layout()
            beam_cut_path = save_figure(fig, os.path.join(OUT_DIR, f"beam_cut_{cross_label.lower()}0_dB.png"), dpi=150)
            plt.close(fig)
            print(f"[INFO] --beam: 保存しました: {beam_cut_path}")

# =========================
# スライスプロット＆ビーム幅(FWHM)解析の生成
# =========================
if GENERATE_SLICES:
    print("Generating slice plots and beam-width (FWHM) analysis...")
    main_orig = Az_orig if args.scan_axis == "az" else El_orig
    cross_orig = El_orig if args.scan_axis == "az" else Az_orig
    main_shifted = Az if args.scan_axis == "az" else El
    cross_shifted = El if args.scan_axis == "az" else Az
    main_name = args.scan_axis.title()
    cross_name = "El" if args.scan_axis == "az" else "Az"
    mask_el0 = np.isclose(cross_orig, 0.0, atol=1e-6)
    if np.any(mask_el0):
        Az_el0 = main_shifted[mask_el0]
        Amp_el0 = np.abs(E_corr[mask_el0])
        Ph_el0 = np.rad2deg(np.angle(E_corr[mask_el0]))
        sort_idx = np.argsort(Az_el0)
        Az_el0, Amp_el0, Ph_el0 = Az_el0[sort_idx], Amp_el0[sort_idx], Ph_el0[sort_idx]

        peak_amp = np.max(Amp_el0)
        with np.errstate(divide='ignore', invalid='ignore'):
            Amp_el0_db = amplitude_to_db(Amp_el0, peak_amp)
        fit_res = analyze_beam_width(Az_el0, Amp_el0)
        valid_idx = amplitude_to_db(Amp_el0, peak_amp, factor=20) >= GAUSS_FIT_CUTOFF_DB

        fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
        axes[0].plot(Az_el0, Amp_el0_db, 'k.', alpha=0.3, label="All Data")
        if np.any(valid_idx):
            Az_fit = Az_el0[valid_idx]
            axes[0].plot(Az_fit, Amp_el0_db[valid_idx], 'ko', markersize=4, label="Fit Range")
            x_fit = np.linspace(Az_fit.min(), Az_fit.max(), 300)
            if fit_res.get('gauss'):
                g_y = gaussian(x_fit, *fit_res['gauss']['popt'])
                with np.errstate(divide='ignore', invalid='ignore'):
                    g_y_db = amplitude_to_db(g_y, peak_amp)
                axes[0].plot(x_fit, g_y_db, 'k--', lw=2,
                             label=f"Gauss FWHM: {fit_res['gauss']['fwhm']:.2f}'")
            if fit_res.get('poly'):
                q_y = fit_res['poly']['poly1d'](x_fit)
                with np.errstate(divide='ignore', invalid='ignore'):
                    q_y_db = amplitude_to_db(np.maximum(q_y, 1e-10), peak_amp)
                axes[0].plot(x_fit, q_y_db, 'k-', label="4th order fit")
            axes[0].set_xlim(Az_fit.min() - 5.0, Az_fit.max() + 5.0)
        reference_level_db = -3.0 * DB_FACTOR / 20
        axes[0].axhline(reference_level_db, color='black', linestyle=':', alpha=0.7,
                        label=f"Reference level: {reference_level_db:g} dB (20-log: -3 dB)")
        axes[0].set_ylim(DB_MIN, 2.0)
        axes[0].set_ylabel("Amplitude [dB]")
        axes[0].set_title(f"{cross_name}=0 Scan: {main_name} offset vs Amplitude [dB] & Phase")
        axes[0].legend(fontsize=14)
        axes[0].grid(True, linestyle='--', alpha=0.5)
        axes[1].plot(Az_el0, Ph_el0, '-', linewidth=1.0, color='black')
        axes[1].set_xlabel(f"{main_name} offset [arcmin]")
        axes[1].set_ylabel("Phase [deg]")
        axes[1].set_ylim(-180, 180)
        axes[1].grid(True, linestyle='--', alpha=0.5)
        format_field_slice_figure(fig, axes, DB_MIN)
        save_figure(fig, os.path.join(OUT_DIR, f"{cross_name.lower()}0_{main_name.lower()}_scan_dB_phase.png"), dpi=150)
        plt.close(fig)

# =========================
# 格子化 (アベレージングによる強固なグリッド作成)
# =========================
tx_arcmin = regular_grid_axis(Az, SCAN_STEP_AZ)
ty_arcmin = regular_grid_axis(El, SCAN_STEP_EL)

tx = tx_arcmin * arcmin_to_rad
ty = ty_arcmin * arcmin_to_rad
nx, ny = len(tx), len(ty)

# 通常解析・MCで同一の格子平均とnearest欠損補間を使う。
mc_layout = grid_layout(Az, El, tx_arcmin, ty_arcmin)
count_grid = mc_layout[1]
valid_cells = count_grid > 0
beam_grid, beam_grid_raw = average_grid(E_corr, mc_layout)
snr_grid, _ = average_grid(SNR, mc_layout)

print(f"[INFO] Grid shape={count_grid.shape}, occupied={np.count_nonzero(valid_cells)}, nearest-filled={np.count_nonzero(~valid_cells)}")
np.savez_compressed(os.path.join(OUT_DIR, "gridding_diagnostic.npz"), count=count_grid, az_arcmin=tx_arcmin, el_arcmin=ty_arcmin, raw=beam_grid_raw, filled=beam_grid)
beam_grid_amp = np.abs(beam_grid)


def draw_beam_slice(axes, coord, amp_db, phase_deg, valid, axis_name, errors=(None, None)):
    for ax, values in zip(axes, (amp_db, phase_deg)):
        plotted = np.clip(values, DB_MIN, 0) if ax is axes[0] else values
        ax.plot(coord, np.where(valid, plotted, np.nan),
                "o-", color="black", markersize=3, linewidth=1.0)
        ax.grid(True, linestyle="--", alpha=0.5)
    plot_slice_errorbars(axes[0], coord, np.where(valid, amp_db, np.nan), errors[0])
    plot_slice_errorbars(axes[1], coord, np.where(valid, phase_deg, np.nan), errors[1], wrapped=True)
    axes[0].set_ylabel("Amplitude [dB]")
    axes[0].set_ylim(DB_MIN, 2.0)
    axes[0].yaxis.set_major_locator(MultipleLocator(10))
    axes[1].set_xlabel(f"{axis_name} offset [arcmin]")
    axes[1].set_ylabel("Phase [deg]")
    axes[1].set_ylim(-180, 180)
    axes[1].yaxis.set_major_locator(MultipleLocator(100))


def save_bidirectional_beam_slices(beam, occupied, az_axis, el_axis,
                                   reference, output_dir, errors=None):
    """Plot both native-grid directions, leaving unmeasured cells as gaps."""
    if not np.isfinite(reference) or reference <= 0:
        reference = 1.0
    linear_amplitude = np.abs(beam)
    amplitude_db = amplitude_to_db(linear_amplitude, reference)
    phase_deg = np.angle(beam, deg=True)
    records = []
    for axis_name, coord, fixed_axis, linear, amp, phase, valid in (
        ("Az", az_axis, el_axis, linear_amplitude, amplitude_db, phase_deg, occupied),
        ("El", el_axis, az_axis, linear_amplitude.T, amplitude_db.T, phase_deg.T, occupied.T),
    ):
        fixed_name = "El" if axis_name == "Az" else "Az"
        directory = os.path.join(output_dir, f"along_{axis_name}_fixed_{fixed_name}")
        os.makedirs(directory, exist_ok=True)
        for index, fixed in enumerate(fixed_axis):
            if not np.any(valid[index]):
                continue
            fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
            amplitude_error, phase_error = slice_error_cut(errors, index, axis_name == "Az")
            draw_beam_slice(axes, coord, amp[index], phase[index], valid[index], axis_name,
                            (amplitude_error, phase_error))
            measured = valid[index] & (linear[index] > 0)
            records.append(pd.DataFrame(dict(slice_axis=axis_name, fixed_coordinate_arcmin=fixed,
                                             coordinate_arcmin=coord, observed=valid[index],
                                             amplitude=np.where(valid[index], linear[index], np.nan),
                                             amplitude_db=np.where(measured, amp[index], np.nan),
                                             phase_deg=np.where(measured, phase[index], np.nan),
                                             amplitude_db_sigma=np.nan if amplitude_error is None else amplitude_error,
                                             phase_deg_sigma=np.nan if phase_error is None else phase_error,
                                             reference_amplitude=reference, db_factor=DB_FACTOR)))
            format_field_slice_figure(fig, axes, DB_MIN)
            label = f"{fixed_name}{index:03d}_{fixed:+.3f}arcmin"
            label = label.replace("+", "p").replace("-", "m").replace(".", "_")
            save_figure(fig, os.path.join(directory, label + ".png"), dpi=150)
            plt.close(fig)
        print(f"[INFO] Beam {axis_name} slices: {directory}")

    if records:
        pd.concat(records, ignore_index=True).to_csv(os.path.join(output_dir, "slices.csv"), index=False)


def check_beam_power(beam, occupied, az_axis, el_axis, diameter, wavelength,
                     output_dir, excess_db, min_power_db):
    """Report bright excesses over a uniform circular aperture model."""
    az, el = np.meshgrid(az_axis, el_axis)
    amplitude = np.abs(beam)
    measured = occupied & np.isfinite(amplitude)
    # Estimate the reference peak near the nominal pointing, away from spikes.
    core = measured & (np.hypot(az, el) <= 8.0)
    if not np.any(core):
        print("[WARN] Beam power check skipped: no measured cells within 8 arcmin.", file=sys.stderr)
        return np.zeros_like(occupied, dtype=bool)
    iy, ix = np.unravel_index(np.argmax(np.where(core, amplitude, -np.inf)), beam.shape)
    reference = amplitude[iy, ix]
    if reference <= 0:
        print("[WARN] Beam power check skipped: main beam peak is zero.", file=sys.stderr)
        return np.zeros_like(occupied, dtype=bool)

    radius = np.hypot(az - az[iy, ix], el - el[iy, ix]) * arcmin_to_rad
    # Allow one grid cell of radial mismatch so Airy nulls do not dominate.
    tolerance = np.hypot(SCAN_STEP_AZ, SCAN_STEP_EL) * arcmin_to_rad
    model_power = np.zeros_like(radius)
    for shift in np.linspace(-tolerance, tolerance, 17):
        u = np.pi * diameter / wavelength * np.maximum(radius + shift, 0)
        response = np.divide(2 * j1(u), u, out=np.ones_like(u), where=u != 0)
        model_power = np.maximum(model_power, response**2)
    with np.errstate(divide="ignore"):
        observed_db = 20 * np.log10(amplitude / reference)
        model_db = 10 * np.log10(model_power)
    difference_db = observed_db - model_db
    flagged = (measured & (radius >= 1.22 * wavelength / diameter)
               & (observed_db >= min_power_db) & (difference_db >= excess_db))
    report = pd.DataFrame({
        "az_arcmin": az[flagged], "el_arcmin": el[flagged],
        "observed_power_db": observed_db[flagged],
        "model_envelope_power_db": model_db[flagged],
        "excess_db": difference_db[flagged],
    }).sort_values("excess_db", ascending=False)
    path = os.path.join(output_dir, "beam_power_anomalies.csv")
    report.to_csv(path, index=False)
    if report.empty:
        print("[INFO] Beam power check: no bright excesses.")
        return flagged
    print(f"[ERROR] Beam power check: {len(report)} anomalous measured cells. Details: {path}",
          file=sys.stderr)
    for row in report.head(10).itertuples(index=False):
        print(f"[ERROR] Az={row.az_arcmin:+.2f}', El={row.el_arcmin:+.2f}': "
              f"observed {row.observed_power_db:.1f} dB, "
              f"model envelope {row.model_envelope_power_db:.1f} dB "
              f"(excess {row.excess_db:+.1f} dB)", file=sys.stderr)
    return flagged


beam_anomaly_mask = check_beam_power(beam_grid_raw, valid_cells, tx_arcmin, ty_arcmin, D, wavelength,
                 OUT_DIR, args.beam_excess_db, args.beam_min_power_db)


def evaluate_main_beam(amp_map, occupied, az_axis, el_axis, snr_map,
                       fit_radius, snr_threshold=None):
    """実測セルの主ビームに軸平行の二次元ガウスを当てはめる。"""
    x_grid, y_grid = np.meshgrid(az_axis, el_axis)
    usable = occupied & np.isfinite(amp_map) & (amp_map > 0)
    if snr_threshold is not None:
        usable &= np.isfinite(snr_map) & (snr_map >= snr_threshold)
    if not np.any(usable):
        raise ValueError("ビームフィットに使用できるセルがありません。")

    peak_index = np.nanargmax(np.where(usable, amp_map, np.nan))
    peak_iy, peak_ix = np.unravel_index(peak_index, amp_map.shape)
    peak_x, peak_y = az_axis[peak_ix], el_axis[peak_iy]
    fit_mask = usable & (np.hypot(x_grid - peak_x, y_grid - peak_y) <= fit_radius)
    if np.count_nonzero(fit_mask) < 10:
        raise ValueError("主ビーム内の有効セルが10個未満です。フィット範囲を広げてください。")

    peak_amplitude = amp_map[peak_iy, peak_ix]
    fit_x, fit_y = x_grid[fit_mask], y_grid[fit_mask]
    fit_amp = amp_map[fit_mask] / peak_amplitude

    def gaussian(coords, amplitude, x0, y0, sigma_x, sigma_y, baseline):
        x, y = coords
        return baseline + amplitude * np.exp(-0.5 * (
            ((x - x0) / sigma_x) ** 2 + ((y - y0) / sigma_y) ** 2))

    # 指定周波数、選択したアンテナ径のビーム幅を初期値に使用。フィット後の幅は自由パラメータ。
    initial_sigma = (1.2 * wavelength / D / arcmin_to_rad) / 2.355
    min_sigma = max(min(np.diff(az_axis).min(), np.diff(el_axis).min()) / 4, 0.05)
    popt, _ = curve_fit(
        gaussian, (fit_x, fit_y), fit_amp,
        p0=(1.0, peak_x, peak_y, max(initial_sigma, min_sigma),
            max(initial_sigma, min_sigma), 0.0),
        bounds=([0, peak_x - fit_radius, peak_y - fit_radius,
                 min_sigma, min_sigma, -0.5],
                [2, peak_x + fit_radius, peak_y + fit_radius,
                 fit_radius * 2, fit_radius * 2, 0.5]),
        maxfev=20000,
    )
    fitted = gaussian((x_grid, y_grid), *popt) * peak_amplitude
    residual = amp_map[fit_mask] - fitted[fit_mask]
    return {
        "parameters": popt, "fitted": fitted, "fit_mask": fit_mask,
        "peak_amplitude": peak_amplitude, "peak_cell": (peak_x, peak_y),
        "residual_rms_fraction": np.sqrt(np.mean(residual ** 2)) / peak_amplitude,
        "n_cells": int(np.count_nonzero(fit_mask)),
    }


fit_result = None
try:
    fit_result = evaluate_main_beam(
        beam_grid_amp, valid_cells, tx_arcmin, ty_arcmin, snr_grid,
        BEAM_FIT_RADIUS_ARCMIN,
        SNR_THRESHOLD if BEAM_FIT_USE_SNR_MASK else None,
    )
except (ValueError, RuntimeError) as exc:
    print(f"メインビームのガウスフィットを実行できませんでした: {exc}")
else:
    amplitude_fit, az0, el0, sigma_az, sigma_el, baseline_fit = fit_result["parameters"]
    center_offset = np.hypot(az0, el0)
    residual_rms = fit_result["residual_rms_fraction"]
    print(f"補正後のメインビーム中心: Az={az0:+.3f}', El={el0:+.3f}' (原点から {center_offset:.3f}' = {center_offset*60:.1f} arcsec)")
    print(f"主ビーム内の振幅残差 RMS: {residual_rms:.4f} (最大振幅比 {100*residual_rms:.2f}%, {fit_result['n_cells']} セル)")
    print(f"ガウス FWHM: Az={2.355*sigma_az:.3f}', El={2.355*sigma_el:.3f}'")

    summary = pd.DataFrame([{
        "az_center_arcmin": az0, "el_center_arcmin": el0,
        "applied_az_offset_arcmin": az_offset, "applied_el_offset_arcmin": el_offset,
        "center_offset_arcmin": center_offset, "center_offset_arcsec": center_offset * 60,
        "amplitude_residual_rms_over_peak": residual_rms,
        "fwhm_az_arcmin": 2.355 * sigma_az, "fwhm_el_arcmin": 2.355 * sigma_el,
        "peak_amplitude": fit_result["peak_amplitude"],
        "gaussian_amplitude_over_peak": amplitude_fit,
        "gaussian_baseline_over_peak": baseline_fit,
        "fit_radius_arcmin": BEAM_FIT_RADIUS_ARCMIN,
        "snr_threshold": SNR_THRESHOLD if BEAM_FIT_USE_SNR_MASK else np.nan,
        "n_fit_cells": fit_result["n_cells"],
    }])
    summary.to_csv(os.path.join(OUT_DIR, "main_beam_gaussian_fit.csv"), index=False)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharex=True, sharey=True)
    displayed = np.where(fit_result["fit_mask"], beam_grid_amp / fit_result["peak_amplitude"], np.nan)
    fitted = np.where(fit_result["fit_mask"], fit_result["fitted"] / fit_result["peak_amplitude"], np.nan)
    panels = (displayed, fitted, displayed - fitted)
    titles = ("Measured / peak", "Gaussian fit / peak", "Residual / peak")
    for ax, panel, title in zip(axes, panels, titles):
        im = ax.pcolormesh(tx_arcmin, ty_arcmin, panel, shading="auto", cmap="RdBu_r" if title.startswith("Residual") else "viridis")
        ax.plot(0, 0, "+", color="white", markeredgewidth=1.5, markersize=9)
        ax.plot(az0, el0, "x", color="red", markeredgewidth=1.7, markersize=8)
        ax.set_title(title)
        ax.set_xlabel("Az offset [arcmin]")
        ax.set_aspect("equal")
        ax.set_xlim(az0 + BEAM_FIT_RADIUS_ARCMIN, az0 - BEAM_FIT_RADIUS_ARCMIN)
        ax.set_ylim(el0 - BEAM_FIT_RADIUS_ARCMIN, el0 + BEAM_FIT_RADIUS_ARCMIN)
        fig.colorbar(im, ax=ax)
    axes[0].set_ylabel("El offset [arcmin]")
    fig.suptitle(f"Center offset: {center_offset*60:.1f} arcsec   Residual RMS / peak: {100*residual_rms:.2f}%")
    fig.tight_layout()
    save_figure(fig, os.path.join(OUT_DIR, "main_beam_gaussian_fit.png"), dpi=150)
    plt.close(fig)

# imshowのextentはセル中心ではなく外縁。配列の列順と座標の向きを合わせ、
# Az軸の反転は軸側で行う（全体図・ズーム図で同じ座標を表示する）。
extent_vals = [tx_arcmin.min() - SCAN_STEP_AZ / 2,
               tx_arcmin.max() + SCAN_STEP_AZ / 2,
               ty_arcmin.min() - SCAN_STEP_EL / 2,
               ty_arcmin.max() + SCAN_STEP_EL / 2]

# =========================
# 複素ビームパターン (Linear & dB)
# =========================
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
im = axes[0].imshow(beam_grid_amp, extent=extent_vals, cmap="viridis", origin='lower', aspect='auto')
fig.colorbar(im, ax=axes[0], label="Amplitude")
axes[0].set_title("Complex Beam Pattern Amplitude"), axes[0].set_xlabel("Az offset [arcmin]"), axes[0].set_ylabel("El offset [arcmin]")

im = axes[1].imshow(np.rad2deg(np.angle(beam_grid)), extent=extent_vals, cmap="twilight", origin='lower', aspect='auto')
fig.colorbar(im, ax=axes[1], label="Phase [deg]")
axes[1].set_title("Complex Beam Pattern Phase"), axes[1].set_xlabel("Az offset [arcmin]")
for ax in axes:
    ax.set_xlim(extent_vals[1], extent_vals[0])
fig.tight_layout(), save_figure(fig, os.path.join(OUT_DIR, "beam_pattern.png"), dpi=150), plt.close(fig)

peak_amp = np.nanmax(beam_grid_amp)
with np.errstate(divide='ignore', invalid='ignore'):
    beam_grid_db = amplitude_to_db(beam_grid_amp, peak_amp)
    beam_grid_db = np.clip(beam_grid_db, a_min=DB_MIN, a_max=0)

# 論文用2枚組: 左が規格化振幅(dB)、右が複素ビームの位相。
plot_db_phase_pair(
    beam_grid_db, np.rad2deg(np.angle(beam_grid)), extent_vals,
    os.path.join(OUT_DIR, "beam_pattern_db_phase.png"))
if ZOOM_SIZE_ARCMIN is not None:
    pair_zoom_label = f"{ZOOM_SIZE_ARCMIN:g}".replace(".", "p")
    plot_db_phase_pair(
        beam_grid_db, np.rad2deg(np.angle(beam_grid)), extent_vals,
        os.path.join(OUT_DIR, f"beam_pattern_db_phase_zoom_{pair_zoom_label}x{pair_zoom_label}arcmin.png"),
        zoom_size=ZOOM_SIZE_ARCMIN)


fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(beam_grid_db, extent=extent_vals, cmap="inferno", vmin=DB_MIN, vmax=0, origin='lower', aspect='auto')
fig.colorbar(im, ax=ax, label="Amplitude [dB]")
ax.set_title("Beam Pattern (dB Scale)"), ax.set_xlabel("Az offset [arcmin]"), ax.set_ylabel("El offset [arcmin]")
ax.set_xlim(extent_vals[1], extent_vals[0])
fig.tight_layout(), save_figure(fig, os.path.join(OUT_DIR, "beam_pattern_dB.png"), dpi=150)
if ZOOM_SIZE_ARCMIN is not None:
    zoom_half_width = ZOOM_SIZE_ARCMIN / 2.0
    zoom_size_label = f"{ZOOM_SIZE_ARCMIN:g}".replace(".", "p")

    # Zoom plots deliberately use beam_grid_amp / beam_grid_db directly.
    # The SNR_THRESHOLD mask is only applied later in the surface-error comparison.
    fig_zoom_linear, ax_zoom_linear = plt.subplots(figsize=(6, 5))
    im_zoom_linear = ax_zoom_linear.imshow(
        beam_grid_amp, extent=extent_vals, cmap="viridis", origin='lower', aspect='auto'
    )
    fig_zoom_linear.colorbar(im_zoom_linear, ax=ax_zoom_linear, label="Amplitude")
    ax_zoom_linear.set_xlim(zoom_half_width, -zoom_half_width)
    ax_zoom_linear.set_ylim(-zoom_half_width, zoom_half_width)
    ax_zoom_linear.set_title(
        f"Beam Pattern (Linear, {ZOOM_SIZE_ARCMIN:g}' x {ZOOM_SIZE_ARCMIN:g}', All SNR)"
    )
    ax_zoom_linear.set_xlabel("Az offset [arcmin]")
    ax_zoom_linear.set_ylabel("El offset [arcmin]")
    fig_zoom_linear.tight_layout()
    save_figure(fig_zoom_linear, 
        os.path.join(OUT_DIR, f"beam_pattern_linear_zoom_{zoom_size_label}x{zoom_size_label}arcmin.png"),
        dpi=150,
    )
    plt.close(fig_zoom_linear)

    fig_zoom_db, ax_zoom_db = plt.subplots(figsize=(6, 5))
    im_zoom_db = ax_zoom_db.imshow(
        beam_grid_db, extent=extent_vals, cmap="inferno", vmin=DB_MIN, vmax=0,
        origin='lower', aspect='auto'
    )
    fig_zoom_db.colorbar(im_zoom_db, ax=ax_zoom_db, label="Amplitude [dB]")
    ax_zoom_db.set_xlim(zoom_half_width, -zoom_half_width)
    ax_zoom_db.set_ylim(-zoom_half_width, zoom_half_width)
    ax_zoom_db.set_title(
        f"Beam Pattern (dB, {ZOOM_SIZE_ARCMIN:g}' x {ZOOM_SIZE_ARCMIN:g}', All SNR)"
    )
    ax_zoom_db.set_xlabel("Az offset [arcmin]")
    ax_zoom_db.set_ylabel("El offset [arcmin]")
    fig_zoom_db.tight_layout()
    save_figure(fig_zoom_db, 
        os.path.join(OUT_DIR, f"beam_pattern_dB_zoom_{zoom_size_label}x{zoom_size_label}arcmin.png"),
        dpi=150,
    )
    plt.close(fig_zoom_db)

    # Linear amplitude, dB amplitude, and phase in one zoomed figure.
    # As with the individual zoom plots, no SNR threshold is applied here.
    beam_grid_phase_deg = np.rad2deg(np.angle(beam_grid))
    fig_zoom_all, axes_zoom = plt.subplots(1, 3, figsize=(16, 5))

    im_zoom_amp = axes_zoom[0].imshow(
        beam_grid_amp, extent=extent_vals, cmap="viridis", origin='lower', aspect='auto'
    )
    axes_zoom[0].set_title("Linear Amplitude")

    im_zoom_amp_db = axes_zoom[1].imshow(
        beam_grid_db, extent=extent_vals, cmap="inferno", vmin=DB_MIN, vmax=0,
        origin='lower', aspect='auto'
    )
    axes_zoom[1].set_title("Amplitude [dB]")

    im_zoom_phase = axes_zoom[2].imshow(
        beam_grid_phase_deg, extent=extent_vals, cmap="twilight", vmin=-180, vmax=180,
        origin='lower', aspect='auto'
    )
    axes_zoom[2].set_title("Phase")

    for ax_zoom in axes_zoom:
        ax_zoom.set_xlim(zoom_half_width, -zoom_half_width)
        ax_zoom.set_ylim(-zoom_half_width, zoom_half_width)
        ax_zoom.set_aspect('equal', adjustable='box')
        ax_zoom.set_xlabel("Az offset [arcmin]")
        ax_zoom.set_ylabel("El offset [arcmin]")

    # 正方形の描画領域に追従するカラーバーを配置し、上下端を揃える。
    for ax_zoom, im_zoom, colorbar_label in zip(
        axes_zoom, (im_zoom_amp, im_zoom_amp_db, im_zoom_phase),
        ("Amplitude", "Amplitude [dB]", "Phase [deg]"),
    ):
        divider = make_axes_locatable(ax_zoom)
        colorbar_ax = divider.append_axes("right", size="5%", pad=0.10)
        fig_zoom_all.colorbar(im_zoom, cax=colorbar_ax, label=colorbar_label)

    fig_zoom_all.suptitle(
        f"Beam Pattern ({ZOOM_SIZE_ARCMIN:g}' x {ZOOM_SIZE_ARCMIN:g}', All SNR)"
    )
    fig_zoom_all.tight_layout()
    save_figure(fig_zoom_all, 
        os.path.join(OUT_DIR, f"beam_pattern_zoom_{zoom_size_label}x{zoom_size_label}arcmin.png"),
        dpi=150,
    )
    plt.close(fig_zoom_all)
plt.close(fig)

# =========================
# FFT -> 開口面電場分布
# =========================
aperture = aperture_from_beam(beam_grid)
aperture_raw = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(beam_grid_raw)))

dtheta_x, dtheta_y = np.mean(np.diff(tx)), np.mean(np.diff(ty))
dx, dy = wavelength / (nx * dtheta_x), wavelength / (ny * dtheta_y)
x, y = (np.arange(nx) - nx // 2) * dx, (np.arange(ny) - ny // 2) * dy
X, Y = np.meshgrid(x, y)
R = np.sqrt(X**2 + Y**2)
mask = R < (D / 2)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
extent_aperture = [x.min(), x.max(), y.min(), y.max()]

# 振幅 (Linear)
aperture_amp = np.abs(aperture)
im = axes[0].imshow(aperture_amp, extent=extent_aperture, cmap="viridis", origin='lower')
fig.colorbar(im, ax=axes[0], label="Amplitude")
axes[0].set_title("Aperture Field Amplitude"), axes[0].set_xlabel("x [m]"), axes[0].set_ylabel("y [m]")

# 振幅 (dBスケール追加)
with np.errstate(divide='ignore', invalid='ignore'):
    aperture_db = amplitude_to_db(aperture_amp, np.nanmax(aperture_amp))
    aperture_db = np.clip(aperture_db, a_min=DB_MIN, a_max=0)
im_db = axes[1].imshow(aperture_db, extent=extent_aperture, cmap="inferno", origin='lower', vmin=DB_MIN, vmax=0)
fig.colorbar(im_db, ax=axes[1], label="Amplitude [dB]")
axes[1].set_title("Aperture Field Amplitude (dB)"), axes[1].set_xlabel("x [m]")

# 位相
im_ph = axes[2].imshow(np.rad2deg(np.angle(aperture)), extent=extent_aperture, cmap="twilight", vmin=-180, vmax=180, origin='lower')
fig.colorbar(im_ph, ax=axes[2], label="Phase [deg]")
axes[2].set_title("Aperture Field Phase (Raw)"), axes[2].set_xlabel("x [m]")

for ax in axes:
    ax.set_xlim(-20, 20), ax.set_ylim(-20, 20)
    format_aperture_axes(ax)
fig.tight_layout()
save_figure(fig, os.path.join(OUT_DIR, "aperture_field_no_circle.png"), dpi=150) # ★点線なし保存

for ax in axes:
    ax.add_patch(plt.Circle((0, 0), D/2, color='black', fill=False, linestyle='--', linewidth=1.5, alpha=0.7))
save_figure(fig, os.path.join(OUT_DIR, "aperture_field.png"), dpi=150) # ★点線あり保存
plt.close(fig)

# 左dB・右位相の開口面図（IFFT直後）。
plot_db_phase_pair(
    aperture_db, np.rad2deg(np.angle(aperture)), extent_aperture,
    os.path.join(OUT_DIR, "aperture_field_db_phase_no_circle.png"), aperture_map=True)

# 欠損セルを 0 とした IFFT。既存の nearest 補間結果とは別ファイルに保存し、
# 後段の位相傾斜除去・鏡面 RMS の計算には使わない。
raw_amp = np.abs(aperture_raw)
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
im = axes[0].imshow(raw_amp, extent=extent_aperture, cmap="viridis", origin="lower")
fig.colorbar(im, ax=axes[0], label="Amplitude")
axes[0].set_title("Aperture Amplitude (missing cells = 0)")
with np.errstate(divide='ignore', invalid='ignore'):
    raw_db = amplitude_to_db(raw_amp, np.max(raw_amp)) if np.max(raw_amp) > 0 else np.full_like(raw_amp, DB_MIN)
    raw_db = np.clip(raw_db, a_min=DB_MIN, a_max=0)
im = axes[1].imshow(raw_db, extent=extent_aperture, cmap="inferno", vmin=DB_MIN, vmax=0, origin="lower")
fig.colorbar(im, ax=axes[1], label="Amplitude [dB]")
axes[1].set_title("Aperture Amplitude (dB)")
im = axes[2].imshow(np.rad2deg(np.angle(aperture_raw)), extent=extent_aperture,
                    cmap="twilight", vmin=-180, vmax=180, origin="lower")
fig.colorbar(im, ax=axes[2], label="Phase [deg]")
axes[2].set_title("Aperture Phase (Raw)")
for ax in axes:
    ax.set_xlim(-20, 20)
    ax.set_ylim(-20, 20)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    format_aperture_axes(ax)
fig.tight_layout()
save_figure(fig, os.path.join(OUT_DIR, "aperture_field_zero_filled_no_circle.png"), dpi=150)
plt.close(fig)

# 同一の振幅スケールで比較する。各画像を独立に正規化すると差が見えにくい。
fig, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
shared_max = max(np.max(aperture_amp), np.max(raw_amp))
for ax, amp, title in zip(axes, (aperture_amp, raw_amp),
                          ("Nearest interpolation", "Missing cells = 0")):
    im = ax.imshow(amp, extent=extent_aperture, cmap="viridis", origin="lower",
                   vmin=0, vmax=shared_max)
    ax.set_title(title)
    ax.set_xlim(-20, 20)
    ax.set_ylim(-20, 20)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    format_aperture_axes(ax)
fig.colorbar(im, ax=axes, label="Amplitude")
save_figure(fig, os.path.join(OUT_DIR, "aperture_interpolation_comparison.png"), dpi=150)
plt.close(fig)
print(f"[INFO] IFFT comparison: {np.count_nonzero(valid_cells)}/{valid_cells.size} observed grid cells")

# =========================
# 位相処理 (180度補正機能)
# =========================
phase_raw = np.angle(aperture)
phase_corrected = correct_aperture_phase(aperture)
phase_unwrapped = phase_corrected

# =========================
# チルト(平面)のみのフィットと除去
# =========================
fit_mask = mask & (R >= FIT_RADIUS_MIN) & (R <= FIT_RADIUS_MAX)

if np.sum(fit_mask) < 10:
    raise ValueError(f"半径{FIT_RADIUS_MIN:g}–{FIT_RADIUS_MAX:g} mに位相傾斜のフィットに必要な画素がありません。")

phase_tilt_only, plane, C_tilt = remove_phase_tilt(phase_unwrapped, X, Y, fit_mask)
diag_dir = Path(OUT_DIR) / "systematics"
diag_dir.mkdir(exist_ok=True)
print(f"[INFO] 位相平面フィット範囲: 半径{FIT_RADIUS_MIN:g}–{FIT_RADIUS_MAX:g} m、{np.count_nonzero(fit_mask)}画素")
tilt_diagnostics(diag_dir, {"coeff": C_tilt}, (tx_arcmin, ty_arcmin),
                 wavelength, az_offset, el_offset, fit_result)
if fit_result is not None:
    def fit_reconstructed_beam(amplitude):
        return evaluate_main_beam(amplitude, valid_cells, tx_arcmin, ty_arcmin, snr_grid,
                                  BEAM_FIT_RADIUS_ARCMIN,
                                  SNR_THRESHOLD if BEAM_FIT_USE_SNR_MASK else None)

    pointing_consistency(diag_dir, aperture, plane, R, fit_mask, D, FIT_RADIUS_MAX,
                         np.array([az_offset, el_offset]), fit_result, fit_reconstructed_beam)

# =========================
# 鏡面マップ（振幅・位相）: 補正後(wrapped)版
# 上の aperture_field.png（振幅Linear/dB + 位相FFT直後）と対にして、
# 180度補正・Tilt除去後の位相（±180度に折り返したwrapped表示）でも
# 同じ3パネル構成（振幅Linear／振幅dB／位相）を出力する。
# =========================
phase_wrapped_deg = np.rad2deg(np.angle(np.exp(1j * phase_tilt_only)))

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

im = axes[0].imshow(aperture_amp, extent=extent_aperture, cmap="viridis", origin='lower')
fig.colorbar(im, ax=axes[0], label="Amplitude")
axes[0].set_title("Aperture Field Amplitude"), axes[0].set_xlabel("x [m]"), axes[0].set_ylabel("y [m]")

im_db = axes[1].imshow(aperture_db, extent=extent_aperture, cmap="inferno", origin='lower', vmin=DB_MIN, vmax=0)
fig.colorbar(im_db, ax=axes[1], label="Amplitude [dB]")
axes[1].set_title("Aperture Field Amplitude (dB)"), axes[1].set_xlabel("x [m]")

im_ph = axes[2].imshow(phase_wrapped_deg, extent=extent_aperture, cmap="twilight", vmin=-180, vmax=180, origin='lower')
fig.colorbar(im_ph, ax=axes[2], label="Phase [deg]")
axes[2].set_title("Aperture Field Phase (Wrapped, Corrected)"), axes[2].set_xlabel("x [m]")

for ax in axes:
    ax.set_xlim(-20, 20), ax.set_ylim(-20, 20)
    format_aperture_axes(ax)
fig.tight_layout()
save_figure(fig, os.path.join(OUT_DIR, "aperture_field_corrected_no_circle.png"), dpi=150) # ★点線なし保存

for ax in axes:
    ax.add_patch(plt.Circle((0, 0), D/2, color='black', fill=False, linestyle='--', linewidth=1.5, alpha=0.7))
save_figure(fig, os.path.join(OUT_DIR, "aperture_field_corrected.png"), dpi=150) # ★点線あり保存
plt.close(fig)

# 左dB・右位相の開口面図（位相傾斜除去後、wrapped）。
plot_db_phase_pair(
    aperture_db, phase_wrapped_deg, extent_aperture,
    os.path.join(OUT_DIR, "aperture_field_corrected_db_phase_no_circle.png"),
    aperture_map=True)

# 平面除去前・Tilt除去の 比較プロット
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# マスクを外し全域表示
phase_before_display = np.rad2deg(phase_unwrapped)
im0 = axes[0].imshow(phase_before_display, extent=extent_aperture, cmap="twilight", vmin=-180, vmax=180, origin='lower')
fig.colorbar(im0, ax=axes[0], label="Phase [deg]")
axes[0].set_title("Aperture Phase (Raw)")
axes[0].set_xlabel("x [m]"), axes[0].set_ylabel("y [m]")

# マスクを外し全域表示
phase_tilt_display = np.rad2deg(phase_tilt_only)
im1 = axes[1].imshow(phase_tilt_display, extent=extent_aperture, cmap="twilight", vmin=-180, vmax=180, origin='lower')
fig.colorbar(im1, ax=axes[1], label="Phase [deg]")
axes[1].set_title("Aperture Phase (Tilt Removed Only)")
axes[1].set_xlabel("x [m]")

for ax in axes:
    ax.set_xlim(-20, 20)
    ax.set_ylim(-20, 20)
    format_aperture_axes(ax)

fig.tight_layout()
save_figure(fig, os.path.join(OUT_DIR, "aperture_phase_comparison_no_circle.png"), dpi=150) # ★点線なし保存

for ax in axes:
    ax.add_patch(plt.Circle((0, 0), D/2, color='black', fill=False, linestyle='--', linewidth=1.5, alpha=0.7))
save_figure(fig, os.path.join(OUT_DIR, "aperture_phase_comparison.png"), dpi=150) # ★点線あり保存
plt.close(fig)

# ==========================================
# チルト（傾き）除去の残差確認用 中央スライスプロット
# ==========================================
phase_deg_masked_tilt = np.where(mask, np.rad2deg(phase_tilt_only), np.nan)
ix_center, iy_center = nx // 2, ny // 2
phase_x_slice = phase_deg_masked_tilt[iy_center, :]
phase_y_slice = phase_deg_masked_tilt[:, ix_center]
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, coord, values, axis_name, color in (
    (axes[0], x, phase_x_slice, 'X', 'black'),
    (axes[1], y, phase_y_slice, 'Y', 'black'),
):
    ax.plot(coord, values, marker='o', color=color, markersize=4,
            label=f'Phase along {axis_name}')
    ax.axvspan(-1.5, 1.5,
               color='0.85', label='Central region (width 3 m)')
    ax.axhline(0, color='black', linestyle='--')
    valid = ~np.isnan(values) & ~((coord >= -CENTER_BLOCK_SIZE_M/2) &
                                  (coord <= CENTER_BLOCK_SIZE_M/2))
    if np.sum(valid) > 2:
        fit = np.polyfit(coord[valid], values[valid], 1)
        ax.plot(coord, np.polyval(fit, coord), color='black', linestyle=':', linewidth=2,
                label=f'Linear Fit (Slope: {fit[0]:.2f} deg/m)')
    ax.set_title(f"Central Slice along {axis_name}-axis (Tilt Check)")
    ax.set_xlabel(f"{axis_name.lower()} [m]")
    ax.set_ylabel("Phase [deg]")
    ax.set_xlim(-D/2, D/2)
    ax.set_ylim(-180, 180)
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend(loc='upper right')
fig.tight_layout()
save_figure(fig, os.path.join(OUT_DIR, "aperture_phase_tilt_check.png"), dpi=150)
plt.close(fig)

phase_after = phase_tilt_only
phase_deg_2d = np.rad2deg(phase_after)
# 外側も表示するため np.where によるマスクを外す
phase_deg_masked = phase_deg_2d

beam_slice_errors, aperture_slice_errors = None, None
make_aperture_slices = GENERATE_APERTURE_SLICES or args.slice_aperture_amp
if args.slice_error_trials and (GENERATE_SLICES or make_aperture_slices):
    used_indices = np.union1d(measurement_indices, on_idx)
    if integrated_beam:
        sigma_used = quadrature_sigma(df["Amp"].to_numpy()[used_indices],
                                      df["SNR"].to_numpy()[used_indices], "mean-amplitude")
        sigma_used[zero_filled[used_indices]] = 0.0
    else:
        sigma_used, imputed = noise_sigmas(df["Amp"].to_numpy()[used_indices],
                                         df["SNR"].to_numpy()[used_indices],
                                         df["Length"].to_numpy()[used_indices],
                                         args.mc_snr_definition, allow_missing=True)
        if np.any(imputed):
            print(f"[INFO] 断面MC: {imputed.sum()}点の雑音を同じ積分時間の有効点の中央値で推定しました。")
    unknown = used_indices[~np.isfinite(sigma_used)]
    if np.any(np.isin(on_idx, unknown)):
        print("[WARN] 断面MC: ON点の雑音を推定できないためエラーバーを省略します。")
    else:
        beam_valid = None
        if GENERATE_SLICES:
            unknown_cells = np.bincount(mc_layout[0][np.isin(measurement_indices, unknown)],
                                        minlength=count_grid.size).reshape(count_grid.shape)
            beam_valid = valid_cells & (unknown_cells == 0) & (np.abs(beam_grid_raw) > 0)
        aperture_valid = (aperture_amp > 0) if make_aperture_slices and not unknown.size else None
        if unknown.size:
            print(f"[WARN] 断面MC: {unknown.size}点の雑音を推定できません。該当ビームセルと開口面のエラーバーを省略します。")
        if (beam_valid is not None and np.any(beam_valid)) or aperture_valid is not None:
            sigma = np.zeros(len(E))
            sigma[used_indices] = np.nan_to_num(sigma_used, nan=0.0)
            seed = 0 if args.mc_seed is None else args.mc_seed
            grids = noisy_grids(E, sigma, input_times_sec, on_idx, measurement_indices, mc_layout, args.slice_error_trials, seed,
                                ON_PHASE_LINEAR_FIT, normalize_amplitude=not integrated_beam, method=args.on_method)
            beam_slice_errors, aperture_slice_errors = slice_noise_errors(
                grids, beam_valid, aperture_valid, X, Y, fit_mask, DB_FACTOR)
            print(f"[INFO] 断面エラーバー: SNR由来の熱雑音1σ、MC {args.slice_error_trials}回（seed={seed}）。")

if GENERATE_SLICES:
    save_bidirectional_beam_slices(
        beam_grid_raw, valid_cells, tx_arcmin, ty_arcmin,
        np.nanmax(np.abs(E_corr)), SLICE_DIR, beam_slice_errors)

if GENERATE_APERTURE_SLICES or args.slice_aperture_amp:
    save_aperture_amplitude_slices(
        x, y, aperture, D, CENTER_BLOCK_SIZE_M, OUT_DIR, DB_MIN, phase_deg_2d,
        slice_range=APERTURE_SLICE_RANGE_M, errors=aperture_slice_errors)

# ==========================================
# 開口面電場分布（位相）の全スライスプロット出力
# ==========================================
if GENERATE_APERTURE_SLICES:
    save_aperture_map_slices(
        x, y, aperture, phase_deg_2d, D, OUT_DIR, DB_MIN,
        slice_range=APERTURE_SLICE_RANGE_M, errors=aperture_slice_errors)
    AP_SLICE_X_DIR = os.path.join(OUT_DIR, "aperture_slice", "along_X_fixed_Y")
    AP_SLICE_Y_DIR = os.path.join(OUT_DIR, "aperture_slice", "along_Y_fixed_X")
    os.makedirs(AP_SLICE_X_DIR, exist_ok=True)
    os.makedirs(AP_SLICE_Y_DIR, exist_ok=True)

    for index, coord, values, fixed_coord, output_dir, prefix in (
        *[(iy, x, phase_deg_masked[iy, :], y[iy], AP_SLICE_X_DIR, 'Y') for iy in range(ny) if np.any(mask[iy, :])],
        *[(ix, y, phase_deg_masked[:, ix], x[ix], AP_SLICE_Y_DIR, 'X') for ix in range(nx) if np.any(mask[:, ix])],
    ):
        fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
        linear = aperture_amp[index, :] if prefix == 'Y' else aperture_amp[:, index]
        draw_aperture_slice(axes, coord, linear, values, fixed_coord, "X" if prefix == "Y" else "Y",
                            D, DB_MIN, APERTURE_SLICE_RANGE_M,
                            slice_error_cut(aperture_slice_errors, index, prefix == "Y"))
        filename = f"slice_{prefix}{index:02d}_{fixed_coord:+.2f}m.png".replace("+", "p").replace("-", "m")
        format_field_slice_figure(fig, axes, DB_MIN)
        save_figure(fig, os.path.join(output_dir, filename), dpi=150)
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for iy in range(ny):
        if np.any(mask[iy, :]):
            axes[0].plot(x, phase_deg_masked[iy, :], alpha=0.25, color='black')
    for ix in range(nx):
        if np.any(mask[:, ix]):
            axes[1].plot(y, phase_deg_masked[:, ix], alpha=0.25, color='black')
    for ax, axis_name in zip(axes, ('X', 'Y')):
        shade_aperture_slice_center(ax, 0.0)
        ax.set_title(f"All {axis_name}-Slices Overlaid")
        ax.set_xlabel(f"{axis_name.lower()} [m]")
        ax.set_ylabel("Phase [deg]")
        limit = 20.0 if APERTURE_SLICE_RANGE_M is None else APERTURE_SLICE_RANGE_M
        ax.set_xlim(-limit, limit)
        ax.set_ylim(-180, 180)
        ax.grid(True, linestyle='--', alpha=0.5)
    fig.tight_layout()
    save_figure(fig, os.path.join(OUT_DIR, "aperture_phase_slices_summary.png"), dpi=150)
    plt.close(fig)

# =========================
# 全断面の複数ページPDF（測定済みのビームセルと開口面の実格子）
# =========================
def beam_report_section(axis_name, coord, fixed_axis, amp_db, phase_deg, occupied):
    indices = np.flatnonzero(np.any(occupied, axis=1))
    fixed_name = "El" if axis_name == "Az" else "Az"

    def plot(axes, index):
        native_index = indices[index]
        draw_beam_slice(axes, coord, amp_db[native_index], phase_deg[native_index],
                        occupied[native_index], axis_name,
                        slice_error_cut(beam_slice_errors, native_index, axis_name == "Az"))

    return SliceSection(f"Beam slices along {axis_name}", f"{fixed_name} offset", "arcmin",
                        fixed_axis[indices], plot)


def aperture_report_section(axis_name, coord, fixed_axis, amp, phase, diameter):
    indices = np.flatnonzero(np.abs(fixed_axis) < diameter / 2)
    fixed_name = "Y" if axis_name == "X" else "X"

    def plot(axes, index):
        native_index = indices[index]
        draw_aperture_slice(axes, coord, amp[native_index], phase[native_index], fixed_axis[native_index],
                            axis_name, diameter, DB_MIN, APERTURE_SLICE_RANGE_M,
                            slice_error_cut(aperture_slice_errors, native_index, axis_name == "X"))

    return SliceSection(f"Aperture slices along {axis_name} (tilt corrected)", fixed_name, "m",
                        fixed_axis[indices], plot)


if GENERATE_SLICES or GENERATE_APERTURE_SLICES or args.slice_aperture_amp:
    slice_sections = []
    if GENERATE_SLICES:
        reference = np.nanmax(np.abs(E_corr))
        if not np.isfinite(reference) or reference <= 0:
            reference = 1.0
        slice_amp_db = amplitude_to_db(np.abs(beam_grid_raw), reference)
        slice_phase_deg = np.angle(beam_grid_raw, deg=True)
        slice_sections.extend([
            beam_report_section("Az", tx_arcmin, ty_arcmin, slice_amp_db, slice_phase_deg, valid_cells),
            beam_report_section("El", ty_arcmin, tx_arcmin, slice_amp_db.T, slice_phase_deg.T, valid_cells.T),
        ])
    if GENERATE_APERTURE_SLICES or args.slice_aperture_amp:
        slice_sections.extend([
            aperture_report_section("X", x, y, aperture_amp, phase_deg_2d, D),
            aperture_report_section("Y", y, x, aperture_amp.T, phase_deg_2d.T, D),
        ])
    report_subtitle = f"{os.path.basename(BEAM_FILE)}  |  {D:g} m  |  {args.frequency_mhz:g} MHz"
    if beam_slice_errors is not None or aperture_slice_errors is not None:
        report_subtitle += "  |  Bars: SNR-derived 1 sigma (thermal noise)"
    slice_report_path = save_slice_report(os.path.join(OUT_DIR, "pdf", "slice_report.pdf"),
                                          slice_sections, report_subtitle)
    if slice_report_path is not None:
        print(f"[INFO] 全断面PDF: {slice_report_path}")

# =========================
# 鏡面誤差計算とマスキング (Tilt除去後、半径2–12 mのRMS評価)
# =========================
surface_tilt_mm = (wavelength / (4 * np.pi) * phase_tilt_only) * 1e3

center_block_mask = ((np.abs(X) <= CENTER_BLOCK_SIZE_M / 2) &
                     (np.abs(Y) <= CENTER_BLOCK_SIZE_M / 2))
# 画素の最遠の角まで円内にある場合のみ採用する。
# 円周に接する画素も除外し、画素中心だけが円内の境界画素は採用しない。
pixel_outer_radius = np.hypot(np.abs(X) + abs(dx) / 2,
                              np.abs(Y) + abs(dy) / 2)
aperture_interior_mask = pixel_outer_radius < D / 2
boundary_pixel_mask = (R < D / 2) & ~aperture_interior_mask
surface_full_aperture_mask = (aperture_interior_mask & ~center_block_mask &
                              np.isfinite(surface_tilt_mm))
if not np.any(surface_full_aperture_mask):
    raise ValueError("中心ブロッキングを除いた開口内に有効な鏡面誤差データがありません。")
rms_full_aperture_tilt = np.sqrt(np.mean(surface_tilt_mm[surface_full_aperture_mask]**2))
surface_rms_mask = ((R >= SURFACE_RMS_RADIUS_MIN_M) &
                    (R <= SURFACE_RMS_RADIUS_MAX_M) &
                    aperture_interior_mask &
                    ~center_block_mask &
                    np.isfinite(surface_tilt_mm))
if not np.any(surface_rms_mask):
    raise ValueError(f"半径{SURFACE_RMS_RADIUS_MIN_M:g}–{SURFACE_RMS_RADIUS_MAX_M:g} mに有効な鏡面誤差データがありません。")
rms_annulus_tilt = np.sqrt(np.mean(surface_tilt_mm[surface_rms_mask]**2))
if np.any(beam_anomaly_mask):
    clean_output_dir = os.path.join(OUT_DIR, "beam_anomaly_removed")
    os.makedirs(clean_output_dir, exist_ok=True)
    # Remove every original sample assigned to a flagged cell, then fill
    # the gaps from surviving samples on the same FFT grid as the original.
    keep = ~beam_anomaly_mask.ravel()[mc_layout[0]]
    clean_layout = grid_layout(Az[keep], El[keep], tx_arcmin, ty_arcmin)
    clean_beam, _ = average_grid(E_corr[keep], clean_layout)
    clean_aperture = aperture_from_beam(clean_beam)
    clean_phase, _, _ = remove_phase_tilt(
        correct_aperture_phase(clean_aperture), X, Y, fit_mask)
    clean_surface_mm = wavelength * 1e3 / (4 * np.pi) * clean_phase
    comparison = []
    for region, rms_mask, original in (
        ("full_aperture", surface_full_aperture_mask, rms_full_aperture_tilt),
        ("annulus", surface_rms_mask, rms_annulus_tilt),
    ):
        cleaned = np.sqrt(np.mean(clean_surface_mm[rms_mask]**2))
        comparison.append({
            "region": region, "original_rms_mm": original,
            "cleaned_rms_mm": cleaned, "change_mm": cleaned - original,
            "removed_cells": int(np.count_nonzero(beam_anomaly_mask)),
            "removed_samples": int(np.count_nonzero(~keep)),
        })
        print(f"[INFO] Surface RMS ({region}, anomaly removal): "
              f"{original:.3f} -> {cleaned:.3f} mm")
    pd.DataFrame(comparison).to_csv(
        os.path.join(clean_output_dir, "surface_rms_beam_anomaly_comparison.csv"), index=False)
    np.savez_compressed(
        os.path.join(clean_output_dir, "surface_beam_anomaly_comparison.npz"),
        x_m=x, y_m=y, original_surface_mm=surface_tilt_mm,
        cleaned_surface_mm=clean_surface_mm,
        full_aperture_rms_mask=surface_full_aperture_mask,
        annulus_rms_mask=surface_rms_mask, beam_anomaly_mask=beam_anomaly_mask)

    clean_beam_amp = np.abs(clean_beam)
    clean_aperture_amp = np.abs(clean_aperture)
    plot_db_phase_pair(
        amplitude_to_db(clean_beam_amp, np.nanmax(clean_beam_amp)),
        np.angle(clean_beam, deg=True), extent_vals,
        os.path.join(clean_output_dir, "beam_pattern_db_phase.png"),
        output_root=clean_output_dir)
    plot_db_phase_pair(
        amplitude_to_db(clean_aperture_amp, np.nanmax(clean_aperture_amp)),
        np.angle(np.exp(1j * clean_phase), deg=True), extent_aperture,
        os.path.join(clean_output_dir, "aperture_field_corrected_db_phase_no_circle.png"),
        aperture_map=True, output_root=clean_output_dir)

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(
        np.where(surface_full_aperture_mask, clean_surface_mm, np.nan),
        extent=[x.min() - dx/2, x.max() + dx/2, y.min() - dy/2, y.max() + dy/2],
        origin="lower", cmap="coolwarm", vmin=-SURFACE_ERR_THRESHOLD_MM,
        vmax=SURFACE_ERR_THRESHOLD_MM)
    fig.colorbar(im, ax=ax, label="Surface Error [mm]")
    ax.set(xlabel="x [m]", ylabel="y [m]", xlim=(-20, 20), ylim=(-20, 20))
    format_aperture_axes(ax)
    ax.add_patch(plt.Circle((0, 0), D / 2, color="black", fill=False,
                            linestyle="--", linewidth=1.5))
    fig.tight_layout()
    save_figure(fig, os.path.join(clean_output_dir, "surface_error.png"),
                dpi=150, output_root=clean_output_dir)
    plt.close(fig)

threshold_rms_mask = surface_rms_mask & (np.abs(surface_tilt_mm) <= SURFACE_ERR_THRESHOLD_MM)
rms_after_thresh_tilt = (
    np.sqrt(np.mean(surface_tilt_mm[threshold_rms_mask]**2))
    if np.any(threshold_rms_mask) else np.nan
)

print(f"\n--- 鏡面精度評価 (Tilt除去のみ) ---")
print(f"[INFO] 開口円周にかかる画素を除外: {np.count_nonzero(boundary_pixel_mask)}画素")
print(f"Surface RMS (直径{D:g} mの開口内、円周にかかる画素と中心{CENTER_BLOCK_SIZE_M:g} m四方を除外、"
      f"{np.count_nonzero(surface_full_aperture_mask)}画素): {rms_full_aperture_tilt:.3f} mm")
print(f"Surface RMS (半径{SURFACE_RMS_RADIUS_MIN_M:g}–{SURFACE_RMS_RADIUS_MAX_M:g} m、{np.count_nonzero(surface_rms_mask)}画素): {rms_annulus_tilt:.3f} mm")
print(f"Surface RMS (同じ円環内、|誤差|≤{SURFACE_ERR_THRESHOLD_MM:g} mm): {rms_after_thresh_tilt:.3f} mm")

# =========================
# 鏡面誤差のプロット出力
# =========================
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
vmin_val, vmax_val = -SURFACE_ERR_THRESHOLD_MM, SURFACE_ERR_THRESHOLD_MM
extent_ap = [x.min() - dx/2, x.max() + dx/2, y.min() - dy/2, y.max() + dy/2]

# マスクを外して全域表示
im0 = axes[0].imshow(surface_tilt_mm, extent=extent_ap, origin='lower', cmap='coolwarm', vmin=vmin_val, vmax=vmax_val)
fig.colorbar(im0, ax=axes[0], label="Surface Error [mm]")
axes[0].set_title("Tilt Only: Full Surface")
axes[0].set_xlabel("x [m]"), axes[0].set_ylabel("y [m]")

# 表示用の閾値マスク（開口外側も表示し、中心の副鏡ブロッキングは除外）
display_threshold_mask = ((np.abs(surface_tilt_mm) <= SURFACE_ERR_THRESHOLD_MM) &
                          ~center_block_mask)
im1 = axes[1].imshow(np.where(display_threshold_mask, surface_tilt_mm, np.nan), extent=extent_ap, origin='lower', cmap='coolwarm', vmin=vmin_val, vmax=vmax_val)
fig.colorbar(im1, ax=axes[1], label="Surface Error [mm]")
axes[1].set_title(f"Tilt Only: Threshold Masking\n(2–12 m RMS: {rms_after_thresh_tilt:.3f} mm)")
axes[1].set_xlabel("x [m]")

# RMSに使用した画素だけを表示
im2 = axes[2].imshow(np.where(surface_rms_mask, surface_tilt_mm, np.nan), extent=extent_ap, origin='lower', cmap='coolwarm', vmin=vmin_val, vmax=vmax_val)
fig.colorbar(im2, ax=axes[2], label="Surface Error [mm]")
axes[2].set_title(f"Tilt Only: {SURFACE_RMS_RADIUS_MIN_M:g}–{SURFACE_RMS_RADIUS_MAX_M:g} m Annulus\n(RMS: {rms_annulus_tilt:.3f} mm)")
axes[2].set_xlabel("x [m]")

for ax in axes:
    ax.set_xlim(-20, 20)
    ax.set_ylim(-20, 20)
    format_aperture_axes(ax)

fig.tight_layout()
save_figure(fig, os.path.join(OUT_DIR, "surface_error_tilt_only_no_circle.png"), dpi=150) # ★点線なし保存

for ax in axes:
    ax.add_patch(plt.Circle((0, 0), D/2, color='black', fill=False, linestyle='--', linewidth=1.5, alpha=0.7))
save_figure(fig, os.path.join(OUT_DIR, "surface_error_tilt_only.png"), dpi=150) # ★点線あり保存
plt.close(fig)

# 表示は中心ブロッキングのみ除外し、開口外側も残す。
# RMSには画素全体が開口円内にある画素のみを使用する。
surface_center_display_mask = ~center_block_mask & np.isfinite(surface_tilt_mm)
fig, ax = plt.subplots(figsize=(8, 7))
im = ax.imshow(np.where(surface_center_display_mask, surface_tilt_mm, np.nan),
               extent=extent_ap, origin='lower', cmap='coolwarm',
               vmin=vmin_val, vmax=vmax_val)
fig.colorbar(im, ax=ax, label="Surface Error [mm]", extend="both")
ax.set_title(f"Central {CENTER_BLOCK_SIZE_M:g} m Square Excluded\n"
             f"RMS within {D:g} m aperture: {rms_full_aperture_tilt:.3f} mm (no error threshold)")
ax.set_xlabel("x [m]")
ax.set_ylabel("y [m]")
ax.set_xlim(-20, 20)
ax.set_ylim(-20, 20)
format_aperture_axes(ax)
fig.tight_layout()
full_aperture_no_circle_path = save_figure(
    fig, os.path.join(OUT_DIR, "surface_error_full_aperture_center_mask_no_circle.png"), dpi=150)
ax.add_patch(plt.Circle((0, 0), D / 2, color='black', fill=False,
                       linestyle='--', linewidth=1.5, alpha=0.7))
full_aperture_out_path = save_figure(
    fig, os.path.join(OUT_DIR, "surface_error_full_aperture_center_mask.png"), dpi=150)
plt.close(fig)
print(f"[INFO] 中心のみマスクした鏡面誤差図（円なし）: {full_aperture_no_circle_path}")
print(f"[INFO] 中心のみマスクした鏡面誤差図（円あり）: {full_aperture_out_path}")

# =========================
# 誤差要因診断（既存の開口面と同じフィット・マスク規約）
# =========================
nominal = dict(aperture=aperture, phase=phase_tilt_only, phase_before=phase_unwrapped,
               surface=surface_tilt_mm, coeff=C_tilt, x=x, y=y, X=X, Y=Y, radius=R,
               dx=dx, dy=dy, period_x=wavelength/dtheta_x, period_y=wavelength/dtheta_y,
               mask=surface_full_aperture_mask, annulus=surface_rms_mask)
axes_angles = (tx_arcmin, ty_arcmin)
pd.DataFrame([dict(frequency_mhz=args.frequency_mhz, full_rms_mm=rms_full_aperture_tilt,
                   annulus_rms_mm=rms_annulus_tilt, aperture_dx_m=dx, aperture_dy_m=dy,
                   full_pixels=int(surface_full_aperture_mask.sum()), annulus_pixels=int(surface_rms_mask.sum()))]).to_csv(
                       os.path.join(OUT_DIR, "analysis_summary.csv"), index=False)
status = []

def run_diagnostic(name, function):
    try:
        function()
    except ValueError as exc:
        status.append(dict(diagnostic=name, status="unavailable", reason=str(exc)))
        print(f"[WARN] {name}: {exc}")
    else:
        status.append(dict(diagnostic=name, status="completed", reason=""))
        print(f"[INFO] {name}: {diag_dir}")

if args.systematics or args.zernike_astigmatism:
    run_diagnostic("zernike_astigmatism", lambda: zernike_astigmatism_diagnostics(
        diag_dir, phase_tilt_only, X, Y, fit_mask, (FIT_RADIUS_MIN, FIT_RADIUS_MAX),
        D, wavelength, args.frequency_mhz, args.meas_elevation, Path(BEAM_FILE).name))
    run_diagnostic("zernike_beam", lambda: zernike_beam_diagnostics(
        diag_dir, aperture, X, Y, fit_mask, D, wavelength, beam_grid_raw, valid_cells,
        axes_angles, fit_result, Path(BEAM_FILE).name, args.meas_elevation))
if args.systematics or args.compare_directions:
    def compare_direction():
        if integrated_beam:
            raise ValueError("方向別解析には個々の観測の時系列beamが必要です。")
        mc_direction = None
        if args.mc_trials:
            used = np.union1d(measurement_indices, on_idx)
            sigmas = np.zeros(len(df))
            sigmas[used], _ = noise_sigmas(df["Amp"].to_numpy()[used], df["SNR"].to_numpy()[used],
                                          df["Length"].to_numpy()[used], args.mc_snr_definition)
            mc_direction = (df["E"].to_numpy(), df["Epoch"].to_numpy(dtype="datetime64[ns]").astype(np.int64)/1e9,
                            on_idx, ON_PHASE_LINEAR_FIT, args.on_method, sigmas, args.mc_trials, args.mc_seed)
        # E_corr now contains the selected map points. Reconstruct a full-index array for the shared routines.
        field_corrected = np.zeros(len(df), dtype=complex)
        field_corrected[measurement_indices] = E_corr
        direction_comparison(diag_dir, df, measurement_indices, Az, El, field_corrected, stationary_on_mask,
                             args.scan_axis, axes_angles, wavelength, D, CENTER_BLOCK_SIZE_M, nominal, mc_direction)
    run_diagnostic("directions", compare_direction)
if args.systematics or args.on_loo:
    def compare_on():
        if integrated_beam:
            raise ValueError("ON診断には観測時系列beamが必要です。")
        all_times = df["Epoch"].to_numpy(dtype="datetime64[ns]").astype(np.int64)/1e9
        on_diagnostics(diag_dir, df, df["E"].to_numpy(), all_times, np.flatnonzero(on_selection_mask),
                       stationary_on_mask, measurement_indices, mc_layout, axes_angles, wavelength, D,
                       CENTER_BLOCK_SIZE_M, nominal, len(on_idx))
    run_diagnostic("on_loo", compare_on)
if args.systematics or args.row_diagnostics:
    run_diagnostic("rows", lambda: row_diagnostics(diag_dir, beam_grid_raw, valid_cells, axes_angles, args.scan_axis, wavelength,
                                                         df, measurement_indices, Az, El, stationary_on_mask))
if args.systematics or args.rms_sensitivity or args.support_mask:
    run_diagnostic("rms_sensitivity", lambda: rms_sensitivity(diag_dir, nominal, axes_angles, wavelength, D, CENTER_BLOCK_SIZE_M,
                                                               (Az, El, E_corr), args.support_mask))
if status:
    pd.DataFrame(status).to_csv(diag_dir / "diagnostics_status.csv", index=False)
    tables = []
    for item, filename in (("directions", "direction_rms.csv"), ("on_loo", "on_calibration_comparison.csv"),
                           ("rms_sensitivity", "rms_sensitivity.csv")):
        if any(result["diagnostic"] == item and result["status"] == "completed" for result in status):
            table = pd.read_csv(diag_dir / filename)
            if "case" not in table:
                table["case"] = table["parameter"].astype(str) + ": " + table["value"].astype(str)
            table.insert(0, "diagnostic", item)
            tables.append(table.reindex(columns=["diagnostic", "case", "full_rms_mm", "delta_mm", "delta_percent"]))
    if tables:
        pd.concat(tables, ignore_index=True).to_csv(diag_dir / "systematics_summary.csv", index=False)

# =========================
# SNR由来の熱雑音による測定値の不確かさ
# =========================
if args.mc_trials:
    mc_seed = args.mc_seed if args.mc_seed is not None else int(np.random.SeedSequence().entropy)
    mc_dir = os.path.join(OUT_DIR, "monte_carlo")
    os.makedirs(mc_dir, exist_ok=True)
    # Noise is needed only for map points or phase-reference points.
    used_indices = np.union1d(measurement_indices, on_idx)
    mc_sigma = np.zeros(len(mc_input_field))
    sigma_used, imputed = noise_sigmas(
        df["Amp"].to_numpy()[used_indices], df["SNR"].to_numpy()[used_indices],
        df["Length"].to_numpy()[used_indices], snr_definition=args.mc_snr_definition)
    mc_sigma[used_indices] = sigma_used
    exposures = used_indices[~zero_filled[used_indices]]
    starts = mc_input_times[exposures]
    ends = starts + df["Length"].to_numpy()[exposures]
    overlap_count = int(np.count_nonzero(starts[1:] < np.maximum.accumulate(ends)[:-1] - 1e-6))
    if overlap_count:
        print(f"[WARN] MC: 積分区間の重なる点が{overlap_count}点あります。"
              "このMCは測定点間の独立雑音を仮定し、重複積分による雑音相関は含みません。")
    noise_table = df.iloc[used_indices][["Epoch", "Length", "Amp", "SNR"]].copy()
    noise_table["sigma_per_quadrature"] = sigma_used
    noise_table["sigma_imputed"] = imputed
    noise_table["used_as_on"] = np.isin(used_indices, on_idx)
    noise_table.to_csv(os.path.join(mc_dir, "noise_sigma.csv"), index=False)
    if np.any(imputed):
        print(f"[WARN] MC: A/SNRを算出できない{np.count_nonzero(imputed)}点は、同じLengthの"
              "有効点の雑音中央値で補いました。noise_sigma.csvを参照してください。")
    print(f"[MC] {args.mc_trials} trials; independent real/imaginary noise; SNR definition={args.mc_snr_definition}; "
          f"ON reference refitted each trial; seed={mc_seed}", flush=True)
    print("[MC] 座標・ピーク移動量・ON採用点・RMSマスクは通常解析の値に固定します。", flush=True)
    def mc_progress(done, total):
        if done == 1 or done == total or done % max(1, total // 10) == 0:
            print(f"[MC] {done}/{total}", flush=True)
    if args.mc_save_inputs:
        np.savez(os.path.join(mc_dir, "inputs.npz"), field=mc_input_field, sigma=mc_sigma,
                 times=mc_input_times, on_indices=on_idx, measurement_indices=measurement_indices,
                 cell=mc_layout[0], count=mc_layout[1], nearest=mc_layout[2],
                 x=X, y=Y, fit_mask=fit_mask,
                 rms_masks=np.stack((surface_full_aperture_mask, surface_rms_mask)),
                 wavelength=wavelength, method=args.on_method, linear_fit=ON_PHASE_LINEAR_FIT)
    mc = run_monte_carlo(
        mc_input_field, mc_sigma, mc_input_times, on_idx, measurement_indices, mc_layout,
        X, Y, fit_mask, (surface_full_aperture_mask, surface_rms_mask), wavelength,
        args.mc_trials, mc_seed, ON_PHASE_LINEAR_FIT, mc_progress, normalize_amplitude=True,
        method=args.on_method, backend=args.mc_backend)
    # Guard against accidental divergence between the nominal and MC pipelines.
    if not np.allclose(mc["nominal_aperture"], aperture, rtol=1e-12, atol=1e-14):
        raise RuntimeError("通常解析とMCの基準開口面が一致しません。")
    mc_factor = wavelength * 1000 / (4 * np.pi)
    mc["tilt_phase_std_rad"] = mc["surface_std_mm"] / mc_factor
    mc["nominal_surface_mm"] = surface_tilt_mm
    mc["x_m"], mc["y_m"] = x, y
    mc["full_aperture_rms_mask"] = surface_full_aperture_mask
    mc["annulus_rms_mask"] = surface_rms_mask
    # Trial maps are dominated by noise and compress poorly. Keep all arrays in the same NPZ.
    np.savez(os.path.join(mc_dir, "uncertainty_maps.npz"), **mc)
    pd.DataFrame({"trial": np.arange(1, args.mc_trials + 1),
                  "full_aperture_rms_mm": mc["rms_trials_mm"][:, 0],
                  "annulus_rms_mm": mc["rms_trials_mm"][:, 1]}).to_csv(
                      os.path.join(mc_dir, "rms_trials.csv"), index=False)
    summary = dict(trials=args.mc_trials, seed=mc_seed, numpy_version=np.__version__, antenna_m=D,
                   requested_backend=args.mc_backend,
                   wavelength_m=wavelength, input_file=os.path.abspath(BEAM_FILE),
                   scope="Thermal-noise propagation conditional on fixed geometry and ON selection; observed data used as signal estimate.",
                   on_phase_method="linear_fit" if ON_PHASE_LINEAR_FIT else ("interpolation" if args.on_method == "linear" else args.on_method),
                   on_amplitude_method=args.on_method + "_interpolation_endpoint_hold",
                   on_count=len(on_idx), on_stride=args.on_stride, on_amp_min=args.on_amp_min,
                   exclude_on_time=[str(t) for t in args.exclude_on_time],
                   include_center_crossings=args.include_center_crossings,
                   center_on_peak=args.center_on_peak,
                   coordinate_shift_arcmin=dict(az=-az_offset, el=-el_offset),
                   scan_width_arcmin=OFFSET_LIMIT_ARCMIN, scan_axis=args.scan_axis,
                   center_block_size_m=CENTER_BLOCK_SIZE_M,
                   fit_radius_m=[FIT_RADIUS_MIN, FIT_RADIUS_MAX],
                   rms_annulus_radius_m=[SURFACE_RMS_RADIUS_MIN_M, SURFACE_RMS_RADIUS_MAX_M],
                   imputed_sigma_count=int(np.count_nonzero(imputed)),
                   overlapping_integration_count=overlap_count,
                   independent_measurement_noise=True,
                   snr_definition=args.mc_snr_definition,
                   sigma_to_amp_over_snr=float(np.sqrt(2 / np.pi)) if args.mc_snr_definition == "mean-amplitude" else 1.0)
    for column, name, nominal in ((0, "full_aperture", rms_full_aperture_tilt),
                                  (1, "annulus", rms_annulus_tilt)):
        values = mc["rms_trials_mm"][:, column]
        summary[name] = dict(nominal_mm=float(nominal), mean_mm=float(values.mean()),
                             std_mm=float(values.std(ddof=1)),
                             p16_mm=float(np.percentile(values, 16)), p84_mm=float(np.percentile(values, 84)),
                             pixels=int(np.count_nonzero((surface_full_aperture_mask, surface_rms_mask)[column])))
        print(f"[MC] {name}: nominal RMS={nominal:.4f} mm; "
              f"trial SD={values.std(ddof=1):.4f} mm; "
              f"16–84%=[{np.percentile(values,16):.4f}, {np.percentile(values,84):.4f}] mm")
    summary["surface_pixel_uncertainty_rms_mm"] = float(np.sqrt(np.mean(
        mc["surface_std_mm"][surface_full_aperture_mask] ** 2)))
    branch_mask = mc["phase_branch_change_fraction"] > 0
    summary["phase_branch_unstable_pixels_in_aperture"] = int(np.count_nonzero(branch_mask & mask))
    summary["phase_branch_unstable_pixels_in_rms_mask"] = int(np.count_nonzero(branch_mask & surface_full_aperture_mask))
    summary["phase_branch_unstable_pixels_in_fit_mask"] = int(np.count_nonzero(branch_mask & fit_mask))
    summary["nominal_phase_folded_pixels_in_rms_mask"] = int(np.count_nonzero((np.abs(np.angle(aperture)) > np.deg2rad(135)) & surface_full_aperture_mask))
    if np.any(branch_mask & mask):
        print("[WARN] MC: 開口内で従来の±135度位相補正の分岐をまたぐ画素があります。"
              "phase_branch_change_fractionを確認してください。")
    with open(os.path.join(mc_dir, "summary.json"), "w", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
    pixel_table = pd.DataFrame({
        "x_m": X.ravel(), "y_m": Y.ravel(),
        "amplitude_std": mc["amplitude_std"].ravel(),
        "raw_phase_circular_std_deg": np.rad2deg(mc["raw_phase_circular_std_rad"]).ravel(),
        "tilt_phase_std_deg": np.rad2deg(mc["tilt_phase_std_rad"]).ravel(),
        "surface_std_mm": mc["surface_std_mm"].ravel(),
        "surface_p16_mm": mc["surface_p16_mm"].ravel(),
        "surface_p84_mm": mc["surface_p84_mm"].ravel(),
        "phase_branch_change_fraction": mc["phase_branch_change_fraction"].ravel(),
        "full_aperture_rms_mask": surface_full_aperture_mask.ravel(),
        "annulus_rms_mask": surface_rms_mask.ravel()})
    pixel_table.to_csv(os.path.join(mc_dir, "pixel_uncertainty.csv"), index=False)
    for name, values, label in (
        ("aperture_amplitude_std", mc["amplitude_std"], "Amplitude SD"),
        ("aperture_raw_phase_std", np.rad2deg(mc["raw_phase_circular_std_rad"]), "Raw phase circular SD [deg]"),
        ("aperture_tilt_phase_std", np.rad2deg(mc["tilt_phase_std_rad"]), "Tilt-removed phase SD [deg]"),
        ("surface_error_std", mc["surface_std_mm"], "Surface error SD [mm]"),
        ("surface_error_std_aperture", np.where(surface_full_aperture_mask, mc["surface_std_mm"], np.nan), "Surface error SD [mm]"),
        ("phase_branch_change_fraction", mc["phase_branch_change_fraction"], "Phase branch change fraction"),
    ):
        fig, ax = plt.subplots(figsize=(8, 7))
        im = ax.imshow(values, extent=extent_ap, origin="lower", cmap="viridis", vmin=0)
        fig.colorbar(im, ax=ax, label=label)
        ax.set(xlabel="x [m]", ylabel="y [m]", xlim=(-20, 20), ylim=(-20, 20))
        format_aperture_axes(ax)
        save_figure(fig, os.path.join(mc_dir, name + ".png"), dpi=150)
        plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(8, 8))
    for column, ax, nominal in ((0, axes[0], rms_full_aperture_tilt), (1, axes[1], rms_annulus_tilt)):
        ax.hist(mc["rms_trials_mm"][:, column], bins="auto", color="0.7", edgecolor="black")
        ax.axvline(nominal, color="black", linestyle="-")
        ax.set(xlabel=("Full-aperture RMS [mm]" if column == 0 else "2–12 m RMS [mm]"), ylabel="Trials")
    fig.tight_layout()
    save_figure(fig, os.path.join(mc_dir, "rms_distribution.png"), dpi=150)
    plt.close(fig)
    print(f"[MC] Results: {mc_dir}")

# =========================
# ★ 低S/Nデータが鏡面に与える影響の定量評価（差分評価）
# =========================
if SNR_THRESHOLD is not None:
    snr_mask = snr_grid >= SNR_THRESHOLD
    beam_grid_filtered = np.where(snr_mask, beam_grid, 0j)
    
    aperture_filtered = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(beam_grid_filtered)))

    phase_filt = np.angle(aperture_filtered)
    threshold_rad = np.deg2rad(135)
    shift_rad = np.deg2rad(180)
    phase_filt = np.where(phase_filt > threshold_rad, phase_filt - shift_rad, phase_filt)
    phase_filt = np.where(phase_filt < -threshold_rad, phase_filt + shift_rad, phase_filt)
    
    if np.sum(fit_mask) > 3:
        Xf_filt, Yf_filt, Zf_filt = X[fit_mask].flatten(), Y[fit_mask].flatten(), phase_filt[fit_mask].flatten()
        A_filt = np.c_[Xf_filt, Yf_filt, np.ones_like(Xf_filt)]
        C_filt, _, _, _ = np.linalg.lstsq(A_filt, Zf_filt, rcond=None)
        plane_filt = C_filt[0]*X + C_filt[1]*Y + C_filt[2]
        phase_after_filt = phase_filt - plane_filt
    else:
        phase_after_filt = phase_filt
    
    surface_filtered_mm = (wavelength / (4 * np.pi) * phase_after_filt) * 1e3

    surface_diff = surface_tilt_mm - surface_filtered_mm
    diff_mask = surface_rms_mask & np.isfinite(surface_diff)
    diff_rms = np.sqrt(np.mean(surface_diff[diff_mask]**2)) if np.any(diff_mask) else np.nan
    
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    vmin_val, vmax_val = -SURFACE_ERR_THRESHOLD_MM, SURFACE_ERR_THRESHOLD_MM

    im0 = axes[0].imshow(surface_tilt_mm, extent=extent_ap, origin='lower', cmap='coolwarm', vmin=vmin_val, vmax=vmax_val)
    axes[0].set_title("Raw Surface (All Data, Tilt Only)")
    
    im1 = axes[1].imshow(surface_filtered_mm, extent=extent_ap, origin='lower', cmap='coolwarm', vmin=vmin_val, vmax=vmax_val)
    axes[1].set_title(f"Filtered Surface (S/N >= {SNR_THRESHOLD}, Tilt Only)")
    
    im2 = axes[2].imshow(surface_diff, extent=extent_ap, origin='lower', cmap='PRGn', vmin=-1.0, vmax=1.0)
    fig.colorbar(im2, ax=axes[2], label="Difference [mm]")
    axes[2].set_title(f"Impact of Low S/N Data\n(2–12 m Difference RMS: {diff_rms:.3f} mm)")

    for ax in axes:
        ax.set_xlabel("x [m]")
        ax.set_xlim(-20, 20)
        ax.set_ylim(-20, 20)
        format_aperture_axes(ax)
    axes[0].set_ylabel("y [m]")

    fig.tight_layout()
    save_figure(fig, os.path.join(OUT_DIR, "surface_quantitative_diff_no_circle.png"), dpi=150) # ★点線なし保存

    for ax in axes:
        ax.add_patch(plt.Circle((0, 0), D/2, color='black', fill=False, linestyle='--', linewidth=1.5, alpha=0.7))
    save_figure(fig, os.path.join(OUT_DIR, "surface_quantitative_diff.png"), dpi=150) # ★点線あり保存
    plt.close(fig)

# =========================
# ★ 空間クロップ（粗解像度での鏡面評価）Tilt 補正のみ
# =========================
if ZOOM_SIZE_ARCMIN is not None:
    zoom_half_width = ZOOM_SIZE_ARCMIN / 2.0
    idx_x = np.where(np.abs(tx_arcmin) <= zoom_half_width)[0]
    idx_y = np.where(np.abs(ty_arcmin) <= zoom_half_width)[0]
    
    if len(idx_x) > 0 and len(idx_y) > 0:
        tx_crop = tx_arcmin[idx_x]
        ty_crop = ty_arcmin[idx_y]
        
        beam_grid_crop = beam_grid[idx_y[0]:idx_y[-1]+1, idx_x[0]:idx_x[-1]+1]
        nx_crop, ny_crop = len(tx_crop), len(ty_crop)
        
        aperture_crop = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(beam_grid_crop)))
        
        dx_crop = wavelength / (nx_crop * dtheta_x)
        dy_crop = wavelength / (ny_crop * dtheta_y)
        
        x_crop = (np.arange(nx_crop) - nx_crop // 2) * dx_crop
        y_crop = (np.arange(ny_crop) - ny_crop // 2) * dy_crop
        X_crop, Y_crop = np.meshgrid(x_crop, y_crop)
        R_crop = np.sqrt(X_crop**2 + Y_crop**2)
        mask_crop = R_crop < (D / 2)
        
        rms_annulus_crop = ((R_crop >= SURFACE_RMS_RADIUS_MIN_M) &
                            (R_crop <= SURFACE_RMS_RADIUS_MAX_M) &
                            ~((np.abs(X_crop) <= CENTER_BLOCK_SIZE_M / 2) &
                              (np.abs(Y_crop) <= CENTER_BLOCK_SIZE_M / 2)))
        
        phase_crop = np.angle(aperture_crop)
        threshold_rad = np.deg2rad(135)
        shift_rad = np.deg2rad(180)
        phase_crop = np.where(phase_crop > threshold_rad, phase_crop - shift_rad, phase_crop)
        phase_crop = np.where(phase_crop < -threshold_rad, phase_crop + shift_rad, phase_crop)
        
        fit_mask_crop = mask_crop & (R_crop >= FIT_RADIUS_MIN) & (R_crop <= FIT_RADIUS_MAX)
        
        if np.sum(fit_mask_crop) > 3 and np.any(rms_annulus_crop):
            Xf_c = X_crop[fit_mask_crop].flatten()
            Yf_c = Y_crop[fit_mask_crop].flatten()
            Zf_c = phase_crop[fit_mask_crop].flatten()
            
            A_c = np.c_[Xf_c, Yf_c, np.ones_like(Xf_c)]
            C_c, _, _, _ = np.linalg.lstsq(A_c, Zf_c, rcond=None)
            
            plane_crop = C_c[0]*X_crop + C_c[1]*Y_crop + C_c[2]
            phase_after_crop = phase_crop - plane_crop
            surface_crop_mm = (wavelength / (4 * np.pi) * phase_after_crop) * 1e3
            
            rms_crop_mask = rms_annulus_crop & np.isfinite(surface_crop_mm)
            rms_crop_annulus = np.sqrt(np.mean(surface_crop_mm[rms_crop_mask]**2))
            
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            vmin_val, vmax_val = -SURFACE_ERR_THRESHOLD_MM, SURFACE_ERR_THRESHOLD_MM
            
            im0 = axes[0].imshow(np.where(surface_rms_mask, surface_tilt_mm, np.nan), extent=extent_ap, origin='lower', cmap='coolwarm', vmin=vmin_val, vmax=vmax_val)
            axes[0].set_title(f"Full Data (Tilt Only, Pixel: {dx:.2f}m x {dy:.2f}m)\n2–12 m RMS: {rms_annulus_tilt:.3f} mm")
            axes[0].set_xlabel("x [m]"), axes[0].set_ylabel("y [m]")
            
            extent_crop = [x_crop.min() - dx_crop/2, x_crop.max() + dx_crop/2, y_crop.min() - dy_crop/2, y_crop.max() + dy_crop/2]
            im1 = axes[1].imshow(np.where(rms_crop_mask, surface_crop_mm, np.nan), extent=extent_crop, origin='lower', cmap='coolwarm', vmin=vmin_val, vmax=vmax_val)
            fig.colorbar(im1, ax=axes[1], label="Surface Error [mm]")
            axes[1].set_title(f"Cropped ({ZOOM_SIZE_ARCMIN:g}' x {ZOOM_SIZE_ARCMIN:g}', Tilt Only, Pixel: {dx_crop:.2f}m x {dy_crop:.2f}m)\n2–12 m RMS: {rms_crop_annulus:.3f} mm")
            axes[1].set_xlabel("x [m]")
            
            for ax in axes:
                ax.set_xlim(-20, 20)
                ax.set_ylim(-20, 20)
                format_aperture_axes(ax)
                
            fig.tight_layout()
            save_figure(fig, os.path.join(OUT_DIR, "surface_cropped_comparison_no_circle.png"), dpi=150) # ★点線なし保存

            for ax in axes:
                ax.add_patch(plt.Circle((0, 0), D/2, color='black', fill=False, linestyle='--', linewidth=1.5, alpha=0.7))
            save_figure(fig, os.path.join(OUT_DIR, "surface_cropped_comparison.png"), dpi=150) # ★点線あり保存
            plt.close(fig)

# =========================
# ★ルッツの式 (Ruze Equation) による表面効率 (eta) のグラフ生成
# 2026-08-27 追加
# =========================
print("\n--- ルッツの式 (Ruze Equation) による表面効率評価 ---")
freq_min = 6.5e9
freq_max = 12.5e9
# 周波数配列 (Hz)
freq_array = np.linspace(freq_min, freq_max, 200)
wavelength_array = c / freq_array

# 半径2–12 mのRMS (mm -> m)
rms_val_m = rms_annulus_tilt * 1e-3

# ルッツの式: eta = exp( - (4 * pi * epsilon / lambda)^2 )
eta_array = np.exp(- (4 * np.pi * rms_val_m / wavelength_array)**2)

fig, ax = plt.subplots(figsize=(8, 6))
# 求めたRMSに対するグラフ
ax.plot(freq_array / 1e9, eta_array, label=f'Calculated 2–12 m RMS: {rms_annulus_tilt:.3f} mm', color='blue', linewidth=2.5)
eta_full_aperture = np.exp(- (4 * np.pi * rms_full_aperture_tilt * 1e-3 / wavelength_array)**2)
ax.plot(freq_array / 1e9, eta_full_aperture,
        label=f'{D:g} m aperture, boundary / central square excluded: {rms_full_aperture_tilt:.3f} mm',
        color='darkorange', linewidth=2.5)

# 比較用リファレンス (0.3mm, 0.7mm, 1.0mm)
for ref_rms_mm in [0.3, 0.7, 1.0]:
    if abs(ref_rms_mm - rms_annulus_tilt) > 0.05:
        ref_eta = np.exp(- (4 * np.pi * (ref_rms_mm * 1e-3) / wavelength_array)**2)
        ax.plot(freq_array / 1e9, ref_eta, linestyle='--', label=f'Ref RMS: {ref_rms_mm:.1f} mm')

ax.set_title("Surface Efficiency vs Frequency (Ruze\'s Equation)", fontsize=18)
ax.set_xlabel("Frequency [GHz]", fontsize=18)
ax.set_ylabel(r"Surface Efficiency ($\eta$)", fontsize=18)
ax.set_xlim(6.5, 12.5)
ax.set_ylim(0, 1.05)
ax.grid(True, linestyle=':', alpha=0.7)
ax.legend(fontsize=14)
fig.tight_layout()

ruze_out_path = os.path.join(OUT_DIR, "ruze_efficiency.png")
ruze_out_path = save_figure(fig, ruze_out_path, dpi=150)
print(f"ルッツの式に基づく効率グラフを生成しました: {ruze_out_path}")
plt.close(fig)

# ==========================================
# 極座標表示（通常のFFTで得た開口面の座標変換）
# ==========================================
def aperture_to_polar(x_axis, y_axis, field, r_max, dr, n_theta):
    """複素開口面 field[y, x] を (r, theta) のセル中心へ線形補間する。

    theta=0 は +x、90度は +y。反時計回り。円対称化・角度平均はしない。
    格子外はNaN（外挿しない）。位相角を直接補間しない。
    戻り値: r中心, theta中心[rad], r境界, theta境界, 複素電場。
    drは表示用の最大サンプリング間隔であり、観測分解能ではない。
    """
    from scipy.interpolate import RegularGridInterpolator

    x_axis = np.asarray(x_axis, dtype=float)
    y_axis = np.asarray(y_axis, dtype=float)
    field = np.asarray(field, dtype=complex)
    if x_axis.ndim != 1 or y_axis.ndim != 1:
        raise ValueError('x, y は1次元座標配列にしてください。')
    if len(x_axis) < 2 or len(y_axis) < 2:
        raise ValueError('x, y はそれぞれ2点以上必要です。')
    if field.shape != (len(y_axis), len(x_axis)):
        raise ValueError('開口面の配列形状は (len(y), len(x)) が必要です。')
    if not (np.all(np.isfinite(x_axis)) and np.all(np.isfinite(y_axis))):
        raise ValueError('座標配列に非有限値があります。')
    if not (np.isfinite(r_max) and r_max > 0 and np.isfinite(dr) and dr > 0):
        raise ValueError('r_max, dr は正の有限値にしてください。')
    if isinstance(n_theta, bool) or int(n_theta) != n_theta or n_theta < 4:
        raise ValueError('n_theta は4以上の整数にしてください。')
    n_theta = int(n_theta)
    # 昇順・降順の座標に対応。field の行列も同時に並べ替える。
    ix, iy = np.argsort(x_axis), np.argsort(y_axis)
    x_axis, y_axis = x_axis[ix], y_axis[iy]
    field = field[np.ix_(iy, ix)]
    if np.any(np.diff(x_axis) <= 0) or np.any(np.diff(y_axis) <= 0):
        raise ValueError('座標配列に重複があります。')

    r_edges = np.linspace(0.0, r_max, int(np.ceil(r_max / dr)) + 1)
    theta_edges = np.linspace(0.0, 2 * np.pi, n_theta + 1)
    radius = (r_edges[:-1] + r_edges[1:]) / 2
    theta = (theta_edges[:-1] + theta_edges[1:]) / 2
    rr, tt = np.meshgrid(radius, theta, indexing='ij')
    points = np.column_stack(((rr * np.sin(tt)).ravel(),
                              (rr * np.cos(tt)).ravel()))
    options = dict(method='linear', bounds_error=False, fill_value=np.nan)
    real = RegularGridInterpolator((y_axis, x_axis), field.real, **options)(points)
    imag = RegularGridInterpolator((y_axis, x_axis), field.imag, **options)(points)
    polar_field = (real + 1j * imag).reshape(rr.shape)
    return radius, theta, r_edges, theta_edges, polar_field


def save_polar_figures(polar_field, r_edges, theta_edges, amplitude_reference,
                       out_dir, name, title, db_min=-45.0, phase_amp_min=0.0):
    """振幅・dB振幅・位相を円形図と角度/半径展開図に保存する。

    dB基準は補間前の元開口面の最大振幅で、v8の直交座標図と共通。
    phase_amp_min はこの基準に対する位相表示用の振幅閾値(0～1)。
    位相は±180度へ折り返した表示。鏡面RMSの再計算には使わない。
    """
    if not np.isfinite(amplitude_reference) or amplitude_reference <= 0:
        raise ValueError('正の有限な基準振幅が必要です。')
    if not np.isfinite(db_min) or db_min >= 0:
        raise ValueError('db_min は負の有限値にしてください。')
    if not np.isfinite(phase_amp_min) or not 0 <= phase_amp_min <= 1:
        raise ValueError('phase_amp_min は0～1にしてください。')
    os.makedirs(out_dir, exist_ok=True)
    amplitude = np.abs(polar_field)
    with np.errstate(divide='ignore', invalid='ignore'):
        amplitude_db = np.clip(amplitude_to_db(amplitude, amplitude_reference), db_min, 0)
    phase = np.rad2deg(np.angle(polar_field))
    phase = np.where(amplitude > phase_amp_min * amplitude_reference, phase, np.nan)
    panels = [
        (amplitude, 'Amplitude', 'Amplitude', 'viridis', 0, amplitude_reference),
        (amplitude_db, 'Amplitude (dB)', 'Amplitude [dB]', 'inferno', db_min, 0),
        (phase, 'Phase', 'Phase [deg]', 'twilight', -180, 180),
    ]
    for circular in (True, False):
        fig, axes = plt.subplots(1, 3, figsize=(17, 5.6),
                                 subplot_kw={'projection': 'polar'} if circular else {})
        for ax, (values, panel_title, label, cmap_name, vmin, vmax) in zip(axes, panels):
            cmap = plt.get_cmap(cmap_name).copy()
            cmap.set_bad('#e6e6e6')
            ax.grid(False)
            horizontal_edges = theta_edges if circular else np.rad2deg(theta_edges)
            im = ax.pcolormesh(horizontal_edges, r_edges, np.ma.masked_invalid(values),
                               shading='flat', cmap=cmap, vmin=vmin, vmax=vmax,
                               rasterized=True)
            if circular:
                ax.set_theta_zero_location('E')
                ax.set_theta_direction(1)
                ax.set_ylim(0, r_edges[-1])
                ax.set_rlabel_position(67.5)
                ax.set_ylabel('Radius [m]', labelpad=27)
            else:
                ax.set_xlim(0, 360)
                ax.set_ylim(0, r_edges[-1])
                ax.set_xticks(np.arange(0, 361, 60))
                ax.set_xlabel('Angle [deg]')
                ax.set_ylabel('Radius [m]')
            ax.grid(True, linestyle=':', linewidth=0.5, alpha=0.5)
            ax.set_title(panel_title, pad=20 if circular else 10)
            fig.colorbar(im, ax=ax, label=label, shrink=0.78, pad=0.1 if circular else 0.03)
        fig.suptitle(title + '\n0 deg = +x, 90 deg = +y; counterclockwise', fontsize=18)
        fig.tight_layout(rect=(0, 0, 1, 0.91))
        kind = 'polar' if circular else 'rtheta'
        path = os.path.join(out_dir, f'aperture_{kind}_{name}.png')
        path = save_figure(fig, path, dpi=160)
        plt.close(fig)
        print(f'[POLAR] {path}')


if GENERATE_POLAR_MAPS:
    # 元の x, y 軸をそのまま採用する。原点・向き・FFTの符号は変更しない。
    polar_r_max = D / 2 if POLAR_R_MAX_M is None else POLAR_R_MAX_M
    polar_dir = os.path.join(OUT_DIR, 'polar')
    polar_r, polar_theta, polar_r_edges, polar_theta_edges, polar_raw = aperture_to_polar(
        x, y, aperture, polar_r_max, POLAR_DR_M, POLAR_N_THETA)
    # v8独自の180度補正と平面除去の結果を、複素電場へ戻して補間。
    # これは raw に平面補正だけをかけたものとは異なる。
    corrected_field = np.abs(aperture) * np.exp(1j * phase_tilt_only)
    _, _, _, _, polar_corrected = aperture_to_polar(
        x, y, corrected_field, polar_r_max, POLAR_DR_M, POLAR_N_THETA)
    amplitude_reference = np.nanmax(np.abs(aperture))
    finite_fraction = np.count_nonzero(np.isfinite(polar_raw)) / polar_raw.size
    if finite_fraction < 1.0:
        print(f'[POLAR] 表示格子の {(1-finite_fraction)*100:.2f}% が元データ範囲外または非有限値です（灰色表示）。')
    print(f'[POLAR] 半径範囲: 0–{polar_r_max:g} m; 表示刻み: '
          f'{polar_r_edges[1]-polar_r_edges[0]:g} m, {360/POLAR_N_THETA:g} deg')
    print(f'[POLAR] 元の開口面格子間隔: dx={abs(dx):.4g} m, dy={abs(dy):.4g} m '
          '(表示刻みを細かくしても観測分解能は向上しません)')
    for name, field, title in (
        ('raw', polar_raw, 'Aperture field: raw FFT result'),
        ('corrected', polar_corrected, 'Aperture field: v8 180-deg correction + tilt removal'),
    ):
        save_polar_figures(field, polar_r_edges, polar_theta_edges,
                           amplitude_reference, polar_dir, name, title,
                           db_min=DB_MIN, phase_amp_min=POLAR_PHASE_AMP_MIN)
    # NPZは再表示用。極座標の各セルは等面積ではないため、単純平均で
    # RMSを再計算しない。v8のRMSは元の直交格子で計算したままとする。
    if SAVE_POLAR_NPZ:
        from io import BytesIO
        npz_buffer = BytesIO()
        np.savez_compressed(
            npz_buffer,
            r_m=polar_r, theta_deg=np.rad2deg(polar_theta),
            r_edges_m=polar_r_edges, theta_edges_deg=np.rad2deg(polar_theta_edges),
            field_raw=polar_raw, field_corrected=polar_corrected,
            x_m=x, y_m=y, aperture_cartesian=aperture,
            phase_tilt_only_cartesian_rad=phase_tilt_only,
            amplitude_reference=amplitude_reference, wavelength_m=wavelength,
            phase_amp_min=POLAR_PHASE_AMP_MIN,
            angle_convention='0 deg = +x; 90 deg = +y; counterclockwise',
        )
        with open(os.path.join(polar_dir, 'aperture_polar_data.npz'), 'wb') as output:
            output.write(npz_buffer.getvalue())
        npz_buffer.close()
        print(f'[POLAR] {os.path.join(polar_dir, "aperture_polar_data.npz")}')

print('完了しました。')














