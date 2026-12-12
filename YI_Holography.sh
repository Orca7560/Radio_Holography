#!/usr/bin/env bash
#
# YI_Holography.sh — ホログラフィ解析の一連の処理を通しで実行する。
#
# 通常モード（既定, 全8ステップ）:
#   1. fringe_search.py                     delay収束
#   2. corr_fringe.py --only-corr        gico3実行
#   3. corr_fringe.py --only-frinZ       frinZ実行（lag未補正）
#   4. group_up_txt_prd.py                  beam_search.txt を作成
#   5. scanning_effect.py                   走査lagを推定
#   6. corr_fringe.py --only-frinZ       frinZ再実行（lag補正あり）
#   7. group_up_txt_prd.py                  beam.txt（最終）を作成
#   8. Holography.py                        ホログラフィ解析
#
# --after-corr モード（通常モードの3〜8を実行）:
#   既存の .cor と観測設定を使い、lagなしのfrinZから暫定beamを再作成する。
#   暫定beamでlagを推定し、lag付きfrinZ、最終beam作成、Holography解析へ進む。
#
# 使い方:
#   ./YI_Holography.sh OBS_CODE [オプション]
#   ./YI_Holography.sh I26184Y
#   ./YI_Holography.sh I26184Y --antenna 34 --cpu 10 --polar
#   ./YI_Holography.sh I26184Y --dry-run
#   ./YI_Holography.sh I26184Y --after-corr
#
# パス規則:
#   SKDファイル: ${OBS_CODE}/${OBS_CODE}${ANTENNA}.skd
#   PRDファイル: ${OBS_CODE}/${OBS_CODE}${ANTENNA}.prd
#   出力先:     ${OBS_CODE}/${OBS_CODE}_${ANTENNA}_${SCAN_AXIS}_${MEAS_ELEVATION}deg[_接尾辞]
#   beamファイル: ${OBS_CODE}/beam_<DOY><観測枝番>[_接尾辞].txt
#               ${OBS_CODE}/beam_<DOY><観測枝番>[_接尾辞]_search.txt
#
set -euo pipefail

# ── スクリプト自身の場所（同じディレクトリのpythonスクリプトを呼ぶ） ──
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY_FRINGE_SEARCH="${SCRIPT_DIR}/fringe_search.py"
PY_CORR_FRINGE="${SCRIPT_DIR}/corr_fringe.py"
PY_GROUP_UP="${SCRIPT_DIR}/group_up_txt_prd.py"
PY_SCANNING="${SCRIPT_DIR}/scanning_effect.py"
PY_HOLOGRAPHY="${SCRIPT_DIR}/Holography.py"

# ── 既定値 ──
ANTENNA="32"
OUTPUT_SUFFIX=""
MEAS_ELEVATION=""
CPU=""
BAND_SPLIT=""
BAND_ALL="false"
FREQUENCY_MHZ=""
SCAN_HALF="false"
OFFSET_SCAN_TIME="0.5"
OFFSET_STEP_TIME=""
ON_LENGTH="10"
RFI=""
FORWARD_DIRECTION="increasing"
SCAN_AXIS="az"
EL_DRIVE_SPEED=""
MASER="false"
ADD_DELAY="false"

# scanning_effect.py は既定で一方固定・他方可動を二通り探索する。corr_fringe.py の
# output=1000 に合わせ、最終探索は既定1ms刻みで行う。
MATCH_TOLERANCE=""
ROW_GAP=""
MIN_SNR=""
MAX_LAG_MS=""
LAG_STEP_MS="1"
LAG_SWEEP_MS=()
GRID_SIZE=""
MODEL_EL_DEG=""
AIRY_RADIUS_ARCMIN=""
BIDIRECTIONAL_LAGS="false"
SCAN_BAND=""          # --band-split 使用時に走査lag推定へ使う帯域を明示指定

# Holography.py 用（スライス出力は既定で両方ON。--no-sliceで両方OFF）
POLAR="false"
EXCLUDE_CENTER_CROSSINGS="false"
HOLOGRAPHY_ON_OPTS=()
HOLOGRAPHY_MC_OPTS=()
SLICE_EXPLICIT="false"
SLICE_BEAM="true"
SLICE_APERTURE="true"
SLICE_RANGE=""
HOLOGRAPHY_PLOT_OPTS=()
HOLOGRAPHY_ANALYSIS_OPTS=()
DB_MIN=""
ZOOM_SIZE=""
CENTER_BLOCK_SIZE=""
HOLOGRAPHY_BAND=""    # --band-split 使用時にHolographyへ渡す帯域を明示指定

INVERT_LAG_SIGN="false"
DRY_RUN="false"
AFTER_CORR="false"

usage() {
    cat <<'EOF'
使い方: YI_Holography.sh OBS_CODE [オプション]

位置引数:
  OBS_CODE                    観測コード（ディレクトリ名。例: I26184Y）

パス関連:
  --antenna {32,34}           測定アンテナ径 [m]。SKD/PRD選択とホログラフィ解析に使用（既定: 32）
                               -> OBS_CODE/OBS_CODE{ANTENNA}.skd / .prd
                               -> 34ではHolography.pyが入力Phaseを反転して解析
  --output-suffix NAME        新しい既定の結果名・beam名に任意の接尾辞を追加
  --meas-elevation DEG        結果ディレクトリ名に用いる仰角 [deg]（既定: PRDの天体名から決定）

corr_fringe.py 関連:
  --cpu N                     gico3実行時のCPUコア数
  --band-split N               8192-8704MHzをN分割して処理（512の約数）
  --on-length SEC             ON判定・ON積分・Holography較正用ONのLength [s]（既定: 10）
  --rfi CHANNELS              frinZのRFIカット指定（例: 0,256）。初回・lag補正後の両方に適用
  --on-amp-min AMP            位相補正用ONの振幅下限（省略時は閾値なし）
  --exclude-on-time EPOCH     指定EpochのONを位相補正の基準から除外（複数回指定可）
                               例: --exclude-on-time "2026/184 08:21:23.00"
  --offset-scan-time SEC      OFF点の積分時間 [s]（既定: 0.5、ON積分時間は--on-length）
  --offset-step-time SEC      OFF点の積分開始刻み [s]（省略時は積分時間と同じ）
  --scan-half                 frinZのoffset走査で最初と最後の積分長を半分にする
  --forward-direction {increasing,decreasing}
                               従来の片方向ラグ指定用。正逆別推定には影響しない
  --scan-axis {az,el}          主走査軸（既定: az）。全解析段階へ引き渡す

group_up_txt_prd.py 関連:
  --el-drive-speed ARCMIN_S    El走査の駆動速度。省略時はPRDから算出
  --maser                     SNRの代わりにFrequencyを取得する
  --add-delay                 出力にRes-Delay列を追加する

scanning_effect.py 関連:
  --match-tolerance SEC       時刻照合の許容誤差[s]
  --row-gap SEC                走査行を区切る時間ギャップ[s]
  --min-snr SNR                lag推定に使う最小SNR
  --max-lag-ms MS              lag探索範囲 ±MS[ms]
  --lag-step-ms MS              正逆別lagの最終探索刻み[ms]（既定: 1）
                               まず20ms以上の粗い格子を探索し、選択候補付近を
                               この刻みで再探索する
  --lag-sweep-ms MS [MS ...]     推定lagの前後指定量でfrinZから再解析（例: 3 5 10 20 50）
  --grid-size N                 比較用グリッドの分割数
  --model-el-deg DEG             Airy主ビーム比較時のAz射影の仰角（既定: 57.3）
  --airy-radius-arcmin ARCMIN    双方向探索で使うAiry主ビーム比較半径（既定: 12）
  --bidirectional-lags           正逆両方向のlagを組として同時探索（既定: 一方固定の探索）
  --scan-band BAND              --band-split使用時、lag推定に使う帯域
                               （例: 8192_8256）。band-split時は必須。
  --invert-lag-sign            正逆両方の推定lagの符号を反転してcorr_fringeへ渡す
                               （符号の定義がscanning_effect.pyとcorr_fringe.py
                               で逆だった場合に使用）

Holography.py 関連:
  --exclude-center-crossings    振幅・位相較正に停止ONのみ使用（既定: 中心通過点も含む）
  --systematics                 往復別・ON LOO・行周期性・RMS感度・非点収差の診断を実行
  --compare-directions          往復別開口面再構成
  --on-loo                      ON補正のleave-one-out・方式比較
  --on-method {linear,cubic,pchip}  ON補間方式
  --on-stride N                 停止ONをN個おきに使用する
  --on-phase-linear-fit         ON位相を全点の直線で近似する
  --center-on-peak              実測セルのピークを原点へ移す
  --scan-width ARCMIN           ビームマップの半幅を指定する
  --row-diagnostics             走査行残差と周期性解析
  --rms-sensitivity             鏡面RMSの評価条件感度解析
  --zernike-astigmatism         開口面位相の非点収差（Noll Z5・Z6）を診断する
  --frequency-mhz MHZ           中心周波数（帯域分割時は帯域名から自動計算）
  --band-all                    --band-split の全サブバンドを個別解析する
  --polar                      開口面の極座標表示を追加する
  --slice-beam                  ビーム断面を出力する（--beam-slice も可）
  --slice-aperture              開口面断面を出力する
  --slice-range M               開口面断面の表示範囲 ±M [m]
  --slice-error-trials N        断面のSNR由来1σのMC試行数（既定: 200、0で非表示）
  --slice-aperture-amp          開口面振幅断面を追加出力する
  --beam                        中央ビーム断面を出力する
  --no-slice                    ビーム/開口面のスライス出力を両方OFFにする
                               （断面指定がなければ既定で両方ON）
  --db-min DB                    dBスケールの下限
  --zoom-size ARCMIN              ビームパターンのズーム幅[arcmin]
  --center-block-size M           副鏡ブロッキングとして除外する正方形の一辺[m]
  --holography-band BAND        --band-split使用時、Holographyに渡す帯域
                               （例: 8192_8256）。band-split時は必須。

実行モード:
  --after-corr                  既存の .cor と観測設定ファイルを使い、lagなしのfrinZから再開する。
                               frinZ（lagなし）→ 暫定beam作成 → lag推定
                               → frinZ（lag補正）→ 最終beam作成 → Holography。
  --dry-run                    実行はせず、各ステップのコマンドを表示するだけ
  -h, --help                    このヘルプを表示する
EOF
}

# ── 引数パース ──
if [[ $# -eq 0 ]]; then
    usage
    exit 1
fi

OBS_CODE="$1"
shift

while [[ $# -gt 0 ]]; do
    case "$1" in
        --antenna)
            if [[ $# -lt 2 ]]; then
                echo "[ERROR] --antenna には 32 か 34 を指定してください。" >&2
                exit 1
            fi
            ANTENNA="$2"; shift 2 ;;
        --output-suffix) OUTPUT_SUFFIX="$2"; shift 2 ;;
        --meas-elevation)
            [[ $# -ge 2 && "$2" != --* ]] || { echo "[ERROR] --meas-elevation には仰角が必要です。" >&2; exit 1; }
            MEAS_ELEVATION="$2"; shift 2 ;;
        --cpu) CPU="$2"; shift 2 ;;
        --band-split) BAND_SPLIT="$2"; shift 2 ;;
        --band-all) BAND_ALL="true"; shift ;;
        --frequency-mhz) FREQUENCY_MHZ="$2"; shift 2 ;;
        --on-length)
            [[ $# -ge 2 && "$2" != --* ]] || { echo "[ERROR] --on-length には秒数が必要です。" >&2; exit 1; }
            ON_LENGTH="$2"; shift 2 ;;
        --rfi)
            [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || { echo "[ERROR] --rfi には値が必要です（例: 0,256）。" >&2; exit 1; }
            RFI="$2"; shift 2 ;;
        --on-amp-min|--exclude-on-time)
            [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || { echo "[ERROR] $1 には値が必要です。" >&2; exit 1; }
            HOLOGRAPHY_ON_OPTS+=("$1" "$2"); shift 2 ;;
        --offset-step-time)
            [[ $# -ge 2 && "$2" != --* ]] || { echo "[ERROR] --offset-step-time には秒数が必要です。" >&2; exit 1; }
            OFFSET_STEP_TIME="$2"; shift 2 ;;
        --offset-scan-time)
            [[ $# -ge 2 && "$2" != --* ]] || { echo "[ERROR] --offset-scan-time には秒数が必要です。" >&2; exit 1; }
            OFFSET_SCAN_TIME="$2"; shift 2 ;;
        --scan-half) SCAN_HALF="true"; shift ;;
        --forward-direction) FORWARD_DIRECTION="$2"; shift 2 ;;
        --scan-axis) SCAN_AXIS="$2"; shift 2 ;;
        --el-drive-speed) EL_DRIVE_SPEED="$2"; shift 2 ;;
        --maser) MASER="true"; shift ;;
        --add-delay) ADD_DELAY="true"; shift ;;
        --match-tolerance) MATCH_TOLERANCE="$2"; shift 2 ;;
        --row-gap) ROW_GAP="$2"; shift 2 ;;
        --min-snr) MIN_SNR="$2"; shift 2 ;;
        --max-lag-ms) MAX_LAG_MS="$2"; shift 2 ;;
        --lag-step-ms) LAG_STEP_MS="$2"; shift 2 ;;
        --lag-sweep-ms)
            shift
            count=0
            while [[ $# -gt 0 && "$1" =~ ^[1-9][0-9]*$ ]]; do
                LAG_SWEEP_MS+=("$1"); shift; count=$((count+1))
            done
            if ((count==0)); then
                echo "[ERROR] --lag-sweep-ms には正の整数msを指定してください。" >&2
                exit 1
            fi ;;
        --grid-size) GRID_SIZE="$2"; shift 2 ;;
        --model-el-deg) MODEL_EL_DEG="$2"; shift 2 ;;
        --airy-radius-arcmin) AIRY_RADIUS_ARCMIN="$2"; shift 2 ;;
        --bidirectional-lags) BIDIRECTIONAL_LAGS="true"; shift ;;
        --scan-band) SCAN_BAND="$2"; shift 2 ;;
        --invert-lag-sign) INVERT_LAG_SIGN="true"; shift ;;
        --exclude-center-crossings) EXCLUDE_CENTER_CROSSINGS="true"; shift ;;
        --mc-trials|--mc-seed|--slice-error-trials)
            [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || { echo "[ERROR] $1 には整数が必要です。" >&2; exit 1; }
            HOLOGRAPHY_MC_OPTS+=("$1" "$2"); shift 2 ;;
        --polar) POLAR="true"; shift ;;
        --slice-beam|--beam-slice|--slice-aperture)
            if [[ "$SLICE_EXPLICIT" == "false" ]]; then
                SLICE_BEAM="false"
                SLICE_APERTURE="false"
                SLICE_EXPLICIT="true"
            fi
            if [[ "$1" == "--slice-aperture" ]]; then
                SLICE_APERTURE="true"
            else
                SLICE_BEAM="true"
            fi
            shift ;;
        --no-slice)
            SLICE_EXPLICIT="true"
            SLICE_BEAM="false"
            SLICE_APERTURE="false"
            shift ;;
        --slice-range)
            [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || { echo "[ERROR] --slice-range には値が必要です。" >&2; exit 1; }
            SLICE_RANGE="$2"; shift 2 ;;
        --systematics|--compare-directions|--on-loo|--row-diagnostics|--rms-sensitivity|--zernike-astigmatism)
            HOLOGRAPHY_PLOT_OPTS+=("$1"); shift ;;
        --on-phase-linear-fit|--center-on-peak)
            HOLOGRAPHY_ANALYSIS_OPTS+=("$1"); shift ;;
        --on-method|--on-stride|--scan-width)
            [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || { echo "[ERROR] $1 には値が必要です。" >&2; exit 1; }
            HOLOGRAPHY_ANALYSIS_OPTS+=("$1" "$2"); shift 2 ;;
        --support-mask)
            [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || { echo "[ERROR] $1 には値が必要です。" >&2; exit 1; }
            HOLOGRAPHY_PLOT_OPTS+=("$1" "$2"); shift 2 ;;
        --slice-aperture-amp|--beam)
            HOLOGRAPHY_PLOT_OPTS+=("$1"); shift ;;
        --db-min) DB_MIN="$2"; shift 2 ;;
        --zoom-size) ZOOM_SIZE="$2"; shift 2 ;;
        --center-block-size) CENTER_BLOCK_SIZE="$2"; shift 2 ;;
        --holography-band) HOLOGRAPHY_BAND="$2"; shift 2 ;;
        --after-corr) AFTER_CORR="true"; shift ;;
        --dry-run) DRY_RUN="true"; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "[ERROR] 不明なオプション: $1" >&2; usage; exit 1 ;;
    esac
done

if [[ "$ANTENNA" != "32" && "$ANTENNA" != "34" ]]; then
    echo "[ERROR] --antenna は 32 か 34 を指定してください: $ANTENNA" >&2
    exit 1
fi
if [[ "$SCAN_AXIS" != "az" && "$SCAN_AXIS" != "el" ]]; then
    echo "[ERROR] --scan-axis は az か el を指定してください: $SCAN_AXIS" >&2
    exit 1
fi

if [[ "$BAND_ALL" == "true" && -z "$BAND_SPLIT" ]]; then
    echo "[ERROR] --band-all には --band-split が必要です。" >&2
    exit 1
fi
if [[ -n "$BAND_SPLIT" ]]; then
    if [[ ! "$BAND_SPLIT" =~ ^[1-9][0-9]*$ ]] || ((512 % BAND_SPLIT != 0)); then
        echo "[ERROR] --band-split は512の約数を指定してください。" >&2
        exit 1
    fi
    if [[ -n "$FREQUENCY_MHZ" ]]; then
        echo "[ERROR] 帯域分割時の周波数は帯域名から決まります。" >&2
        exit 1
    fi
    if [[ -z "$SCAN_BAND" ]]; then
        echo "[ERROR] --band-split 使用時は --scan-band で走査lag推定に使う帯域を指定してください（例: 8192_8256）。" >&2
        exit 1
    fi
    if [[ "$BAND_ALL" == "true" && -z "$HOLOGRAPHY_BAND" ]]; then
        HOLOGRAPHY_BAND="$SCAN_BAND"
    fi
    if [[ -z "$HOLOGRAPHY_BAND" ]]; then
        echo "[ERROR] --band-split 使用時は --holography-band でHolographyに渡す帯域を指定してください（例: 8192_8256）。" >&2
        exit 1
    fi
    BAND_WIDTH=$((512 / BAND_SPLIT))
    for selected_band in "$SCAN_BAND" "$HOLOGRAPHY_BAND"; do
        if [[ ! "$selected_band" =~ ^([0-9]{4})_([0-9]{4})$ ]]; then
            echo "[ERROR] 帯域名が不正です: $selected_band" >&2
            exit 1
        fi
        low=${BASH_REMATCH[1]}; high=${BASH_REMATCH[2]}
        if ((low < 8192 || high > 8704 || high-low != BAND_WIDTH || (low-8192) % BAND_WIDTH != 0)); then
            echo "[ERROR] 指定された帯域は分割設定と一致しません: $selected_band" >&2
            exit 1
        fi
    done
fi

# ── パス構築 ──
SKD_FILE="${OBS_CODE}/${OBS_CODE}${ANTENNA}.skd"
PRD_FILE="${OBS_CODE}/${OBS_CODE}${ANTENNA}.prd"

for f in "$SKD_FILE" "$PRD_FILE"; do
    if [[ ! -f "$f" ]]; then
        echo "[ERROR] 見つかりません: $f" >&2
        exit 1
    fi
done

OBS_NAME="$(basename "$OBS_CODE")"
if [[ ! "$OBS_NAME" =~ ^I[0-9]{2}([0-9]{3})Y([A-Za-z]*)$ ]]; then
    echo "[ERROR] 観測コードの形式が不正です: $OBS_NAME（例: I26323YA）" >&2
    exit 1
fi
BEAM_ID="${BASH_REMATCH[1]}${BASH_REMATCH[2]^^}"
TARGET_NAME=$(awk '$1 == "*" && toupper($2) == "EXPER" {sub(/\r$/, "", $3); print $3; exit}' "$PRD_FILE")
if [[ -z "$TARGET_NAME" ]]; then
    TARGET_NAME=$(awk '$1 == "$SKED" {in_sked=1; next} in_sked && $1 !~ /^\*/ && NF {print $1; exit}' "$SKD_FILE")
fi
if [[ -z "$MEAS_ELEVATION" ]]; then
    case "${TARGET_NAME^^}" in
        3C273) MEAS_ELEVATION=57 ;;
        3C454.3|3C4543) MEAS_ELEVATION=72 ;;
        J1924|J1924-2914) MEAS_ELEVATION=27 ;;
        *) echo "[ERROR] 天体 '$TARGET_NAME' の仰角が未登録です。--meas-elevation DEG を指定してください。" >&2; exit 1 ;;
    esac
fi
if [[ ! "$MEAS_ELEVATION" =~ ^[0-9]+(\.[0-9]+)?$ ]] || ! awk -v el="$MEAS_ELEVATION" 'BEGIN {exit !(el >= 0 && el <= 90)}'; then
    echo "[ERROR] --meas-elevation は0～90の数値で指定してください。" >&2
    exit 1
fi
OUTPUT_DIR="${OBS_CODE}/${OBS_NAME}_${ANTENNA}_${SCAN_AXIS}_${MEAS_ELEVATION}deg${OUTPUT_SUFFIX:+_${OUTPUT_SUFFIX}}"
BEAM_BASENAME="beam_${BEAM_ID}${OUTPUT_SUFFIX:+_${OUTPUT_SUFFIX}}"
BEAM_SEARCH_FILE="${OBS_CODE}/${BEAM_BASENAME}_search.txt"
BEAM_FINAL_FILE="${OBS_CODE}/${BEAM_BASENAME}.txt"

if [[ "$AFTER_CORR" == "true" && "$DRY_RUN" != "true" ]]; then
    step_xml_found="false"
    for xml_file in "$OBS_CODE"/*_KL_X_step*.xml; do
        if [[ -f "$xml_file" && "$xml_file" != *_fringe_search* ]]; then
            step_xml_found="true"
            break
        fi
    done
    if [[ "$step_xml_found" != "true" ]]; then
        echo "[ERROR] --after-corr に必要なステップXMLがありません: $OBS_CODE" >&2
        exit 1
    fi
    cor_dirs=("$OBS_CODE/step_cor")
    if [[ -n "$BAND_SPLIT" ]]; then
        cor_dirs=("$OBS_CODE/step_cor/$SCAN_BAND" "$OBS_CODE/step_cor/$HOLOGRAPHY_BAND")
    fi
    for cor_dir in "${cor_dirs[@]}"; do
        if ! compgen -G "$cor_dir/*.cor" > /dev/null; then
            echo "[ERROR] --after-corr に必要な .cor ファイルがありません: $cor_dir" >&2
            exit 1
        fi
    done
fi

# ── 実行ヘルパー ──
# dry-run時は表示のみ。それ以外は実行し、失敗したら即座に停止する（set -e）。
run() {
    echo "+ $*"
    if [[ "$DRY_RUN" != "true" ]]; then
        "$@"
    fi
}

step() {
    echo
    echo "=== [$1] $2 ==="
}

# corr_fringe.py --only-corr は gico3実行のみを行うため、band-split /
# scan-half / forward-direction は意味を持たない（--cpu のみ有効）。
corr_fringe_corr_opts=()
[[ -n "$CPU" ]] && corr_fringe_corr_opts+=(--cpu "$CPU")

# corr_fringe.py --only-frinZ（frinZ実行）に共通で渡すオプション
corr_fringe_common_opts=(--offset-scan-time "$OFFSET_SCAN_TIME" --on-length "$ON_LENGTH")
[[ -n "$RFI" ]] && corr_fringe_common_opts+=(--rfi "$RFI")
[[ -n "$OFFSET_STEP_TIME" ]] && corr_fringe_common_opts+=(--offset-step-time "$OFFSET_STEP_TIME")
[[ -n "$CPU" ]] && corr_fringe_common_opts+=(--cpu "$CPU")
[[ -n "$BAND_SPLIT" ]] && corr_fringe_common_opts+=(--band-split "$BAND_SPLIT")
[[ "$SCAN_HALF" == "true" ]] && corr_fringe_common_opts+=(--scan-half)
corr_fringe_common_opts+=(--forward-direction "$FORWARD_DIRECTION")
corr_fringe_common_opts+=(--scan-axis "$SCAN_AXIS")
corr_fringe_common_opts+=(--skd "$(basename "$SKD_FILE")")

group_up_common_opts=(--antenna "$ANTENNA")
group_up_common_opts+=(--scan-axis "$SCAN_AXIS")
[[ -n "$EL_DRIVE_SPEED" ]] && group_up_common_opts+=(--el-drive-speed "$EL_DRIVE_SPEED")
[[ "$MASER" == "true" ]] && group_up_common_opts+=(--maser)
[[ "$ADD_DELAY" == "true" ]] && group_up_common_opts+=(--add-delay)
[[ -n "$BAND_SPLIT" ]] && group_up_common_opts+=(--band-split "$BAND_SPLIT")

group_beam() (
    local output_file="$1" band="$2" grouped_file="$1" marker=""
    local group_opts=(--input "$OBS_CODE" --prd "$PRD_FILE" "${group_up_common_opts[@]}")
    if [[ -n "$BAND_SPLIT" ]]; then
        grouped_file="$OBS_CODE/beam_${band}.txt"
    else
        group_opts+=(--output "$output_file")
    fi

    # group_up can return without writing a file (e.g. if PRD parsing fails).
    if [[ "$AFTER_CORR" == "true" && "$DRY_RUN" != "true" ]]; then
        marker=$(mktemp "$OBS_CODE/.beam_group_XXXXXX")
        trap 'rm -f -- "$marker"' EXIT
    fi
    run python3 "$PY_GROUP_UP" "${group_opts[@]}"
    if [[ "$DRY_RUN" != "true" ]]; then
        if [[ ! -f "$grouped_file" || ( -n "$marker" && ! "$grouped_file" -nt "$marker" ) ]]; then
            echo "[ERROR] 今回の群化で $grouped_file が作成されませんでした。frinZの出力とPRDを確認してください。" >&2
            exit 1
        fi
    fi
    if [[ -n "$BAND_SPLIT" ]]; then
        run cp "$grouped_file" "$output_file"
    fi
)

scanning_opts=()
scanning_opts+=(--scan-axis "$SCAN_AXIS")
[[ "$SCAN_AXIS" == "el" && -n "$EL_DRIVE_SPEED" ]] && scanning_opts+=(--scan-speed "$EL_DRIVE_SPEED")
[[ -n "$MATCH_TOLERANCE" ]] && scanning_opts+=(--match-tolerance "$MATCH_TOLERANCE")
[[ -n "$ROW_GAP" ]] && scanning_opts+=(--row-gap "$ROW_GAP")
[[ -n "$MIN_SNR" ]] && scanning_opts+=(--min-snr "$MIN_SNR")
[[ -n "$MAX_LAG_MS" ]] && scanning_opts+=(--max-lag-ms "$MAX_LAG_MS")
scanning_opts+=(--lag-step-ms "$LAG_STEP_MS")
[[ -n "$GRID_SIZE" ]] && scanning_opts+=(--grid-size "$GRID_SIZE")
[[ -n "$MODEL_EL_DEG" ]] && scanning_opts+=(--model-el-deg "$MODEL_EL_DEG")
[[ -n "$AIRY_RADIUS_ARCMIN" ]] && scanning_opts+=(--airy-radius-arcmin "$AIRY_RADIUS_ARCMIN")
[[ "$BIDIRECTIONAL_LAGS" == "true" ]] && scanning_opts+=(--bidirectional-lags)

# スライス出力は既定で両方ON。明示指定があれば選択された断面のみ出力する。
holography_opts=()
holography_opts+=(--antenna "$ANTENNA" --meas-elevation "$MEAS_ELEVATION")
if [[ -n ${HOLOGRAPHY_ANALYSIS_OPTS[0]+set} ]]; then
    holography_opts+=("${HOLOGRAPHY_ANALYSIS_OPTS[@]}")
fi
# Bash 4.3以前のset -uでは、初期化済みでも空配列の[@]展開が失敗する。
# 要素が存在する場合だけ展開し、未指定時は引数を追加しない。
if [[ -n ${HOLOGRAPHY_MC_OPTS[0]+set} ]]; then
    holography_opts+=("${HOLOGRAPHY_MC_OPTS[@]}")
fi
holography_opts+=(--on-length "$ON_LENGTH")
if [[ -n ${HOLOGRAPHY_ON_OPTS[0]+set} ]]; then
    holography_opts+=("${HOLOGRAPHY_ON_OPTS[@]}")
fi
[[ "$EXCLUDE_CENTER_CROSSINGS" == "true" ]] && holography_opts+=(--exclude-center-crossings)
holography_opts+=(--scan-axis "$SCAN_AXIS")
[[ "$POLAR" == "true" ]] && holography_opts+=(--polar)
[[ "$SLICE_BEAM" == "true" ]] && holography_opts+=(--slice-beam)
[[ "$SLICE_APERTURE" == "true" ]] && holography_opts+=(--slice-aperture)
[[ -n "$SLICE_RANGE" ]] && holography_opts+=(--slice-range "$SLICE_RANGE")
if [[ -n ${HOLOGRAPHY_PLOT_OPTS[0]+set} ]]; then
    holography_opts+=("${HOLOGRAPHY_PLOT_OPTS[@]}")
fi
[[ -n "$DB_MIN" ]] && holography_opts+=(--db-min "$DB_MIN")
[[ -n "$ZOOM_SIZE" ]] && holography_opts+=(--zoom-size "$ZOOM_SIZE")
[[ -n "$CENTER_BLOCK_SIZE" ]] && holography_opts+=(--center-block-size "$CENTER_BLOCK_SIZE")

echo "OBS_CODE     : $OBS_CODE"
echo "TARGET       : $TARGET_NAME"
echo "MEAS_ELEVATION: ${MEAS_ELEVATION} deg"
echo "ANTENNA      : $ANTENNA"
if [[ "$ANTENNA" == "34" ]]; then
    echo "INPUT_PHASE  : Holography.pyで符号反転（ON点を含む）"
else
    echo "INPUT_PHASE  : 符号変更なし"
fi
echo "SCAN_AXIS    : $SCAN_AXIS"
echo "SKD_FILE     : $SKD_FILE"
echo "PRD_FILE     : $PRD_FILE"
echo "OUTPUT_DIR   : $OUTPUT_DIR"
echo "BEAM_SEARCH  : $BEAM_SEARCH_FILE"
echo "BEAM_FINAL   : $BEAM_FINAL_FILE"
[[ -n "$BAND_SPLIT" ]] && echo "BAND_SPLIT   : $BAND_SPLIT (scan-band=$SCAN_BAND, holography-band=$HOLOGRAPHY_BAND)"
[[ "$AFTER_CORR" == "true" ]] && echo "MODE         : --after-corr（既存の .cor でlagなしのfrinZから再開）"

# 選択された正逆の組をbest_lags.csvから読み取る。推定結果は丸めない。
read_lag_pair() {
    local csv_path="$1"
    python3 - "$csv_path" "$INVERT_LAG_SIGN" <<'PYEOF'
import csv
import math
import sys
csv_path, invert = sys.argv[1], sys.argv[2] == "true"
with open(csv_path, newline="", encoding="utf-8") as source:
    rows = list(csv.DictReader(source))
if len(rows) != 1:
    print("[ERROR] best_lags.csv に選択結果が1行必要です。", file=sys.stderr)
    sys.exit(1)
plus = float(rows[0]["lag_increasing_ms"])
minus = float(rows[0]["lag_decreasing_ms"])
if not math.isfinite(plus) or not math.isfinite(minus):
    print("[ERROR] best_lags.csv のラグが有限値ではありません。", file=sys.stderr)
    sys.exit(1)
if invert:
    plus, minus = -plus, -minus
print(f"{plus:g} {minus:g}")
PYEOF
}

step_index=0
step_total=8
if [[ "$AFTER_CORR" == "true" ]]; then
    step_total=6
else
    # ── 1. fringe_search.py : delay収束 ──
    step "$((++step_index))/$step_total" "fringe_search.py（delay収束）"
    run python3 "$PY_FRINGE_SEARCH" --workdir "$OBS_CODE"

    # ── 2. corr_fringe.py --only-corr : gico3実行 ──
    step "$((++step_index))/$step_total" "corr_fringe.py --only-corr（gico3実行）"
    run python3 "$PY_CORR_FRINGE" "$OBS_CODE" --only-corr \
    "${corr_fringe_corr_opts[@]+"${corr_fringe_corr_opts[@]}"}"
fi

# ── corr_fringe.py --only-frinZ : frinZ実行（lagなし） ──
step "$((++step_index))/$step_total" "corr_fringe.py --only-frinZ（lag未補正）"
run python3 "$PY_CORR_FRINGE" "$OBS_CODE" --only-frinZ "${corr_fringe_common_opts[@]}"

# ── group_up_txt_prd.py : beam_search.txt 作成 ──
step "$((++step_index))/$step_total" "group_up_txt_prd.py（${BEAM_SEARCH_FILE} 作成）"
group_beam "$BEAM_SEARCH_FILE" "$SCAN_BAND"

# ── scanning_effect.py : 走査lag推定 ──
step "$((++step_index))/$step_total" "scanning_effect.py（走査lag推定, 探索刻み ${LAG_STEP_MS} ms）"
run python3 "$PY_SCANNING" "$BEAM_SEARCH_FILE" --prd "$PRD_FILE" \
    --outdir "${OBS_CODE}/scanning_result" "${scanning_opts[@]}"

BEST_LAGS_CSV="${OBS_CODE}/scanning_result/best_lags.csv"

if [[ "$DRY_RUN" == "true" ]]; then
    BEST_INCREASING_MS="0"
    BEST_DECREASING_MS="0"
else
    lag_pair=$(read_lag_pair "$BEST_LAGS_CSV")
    read -r BEST_INCREASING_MS BEST_DECREASING_MS <<< "$lag_pair"
fi

echo "[INFO] 推定lag（${SCAN_AXIS}増加=${BEST_INCREASING_MS} ms, ${SCAN_AXIS}減少=${BEST_DECREASING_MS} ms, 符号反転=${INVERT_LAG_SIGN}）"

# ── corr_fringe.py --only-frinZ : frinZ再実行（lag補正あり） ──
step "$((++step_index))/$step_total" "corr_fringe.py --only-frinZ（正逆別lag補正）"
run python3 "$PY_CORR_FRINGE" "$OBS_CODE" --only-frinZ \
    --scan-lag-increasing-ms "$BEST_INCREASING_MS" \
    --scan-lag-decreasing-ms "$BEST_DECREASING_MS" "${corr_fringe_common_opts[@]}"

# ── group_up_txt_prd.py : beam.txt（最終）作成 ──
step "$((++step_index))/$step_total" "group_up_txt_prd.py（${BEAM_FINAL_FILE} 作成）"
group_beam "$BEAM_FINAL_FILE" "$HOLOGRAPHY_BAND"

# ── Holography.py : ホログラフィ解析 ──
step "$((++step_index))/$step_total" "Holography.py（ホログラフィ解析）"
if [[ -n "$BAND_SPLIT" ]]; then
    band_low=${HOLOGRAPHY_BAND%_*}
    band_high=${HOLOGRAPHY_BAND#*_}
    center_mhz=$(awk -v a="$band_low" -v b="$band_high" 'BEGIN{print (a+b)/2}')
    run python3 "$PY_HOLOGRAPHY" --input "$BEAM_FINAL_FILE" --output "$OUTPUT_DIR" "${holography_opts[@]}" --frequency-mhz "$center_mhz"
else
    if [[ -n "$FREQUENCY_MHZ" ]]; then
        holography_opts+=(--frequency-mhz "$FREQUENCY_MHZ")
    fi
    run python3 "$PY_HOLOGRAPHY" --input "$BEAM_FINAL_FILE" --output "$OUTPUT_DIR" "${holography_opts[@]}"
fi

if [[ "$BAND_ALL" == "true" ]]; then
    band_root="$OUTPUT_DIR/subbands"
    run mkdir -p "$band_root"
    summary_files=()
    for ((low=8192; low<8704; low+=BAND_WIDTH)); do
        high=$((low+BAND_WIDTH))
        band_name="${low}_${high}"
        center_mhz=$(awk -v a="$low" -v b="$high" 'BEGIN{print (a+b)/2}')
        if [[ "$band_name" == "$HOLOGRAPHY_BAND" ]]; then
            summary_files+=("$OUTPUT_DIR/analysis_summary.csv")
        else
            band_output="$band_root/$band_name"
            run python3 "$PY_HOLOGRAPHY" --input "$OBS_CODE/beam_${band_name}.txt" --output "$band_output" "${holography_opts[@]}" --frequency-mhz "$center_mhz"
            summary_files+=("$band_output/analysis_summary.csv")
        fi
    done
    run python3 -c 'import pandas as pd,sys; pd.concat([pd.read_csv(p) for p in sys.argv[2:]], ignore_index=True).sort_values("frequency_mhz").to_csv(sys.argv[1], index=False)' "$band_root/subband_rms.csv" "${summary_files[@]}"
fi

echo
# Each sensitivity case has isolated frinZ output and reuses the existing correlation data.
if [[ -n ${LAG_SWEEP_MS[0]+set} ]]; then
    step "lag sweep" "走査lagの感度解析"
    obs_abs=$(cd "$OBS_CODE" && pwd)
    run mkdir -p "$OUTPUT_DIR/lag_sweep"
    if [[ "$DRY_RUN" == "true" ]]; then
        sweep_root="$OUTPUT_DIR/lag_sweep/dry-run"
    else
        sweep_root=$(mktemp -d "$OUTPUT_DIR/lag_sweep/run_XXXXXX")
        printf 'direction,delta_ms,lag_increasing_ms,lag_decreasing_ms,status,summary_path\n' > "$sweep_root/cases.csv"
        printf 'baseline,0,%s,%s,completed,%s\n' "$BEST_INCREASING_MS" "$BEST_DECREASING_MS" "$OUTPUT_DIR/analysis_summary.csv" >> "$sweep_root/cases.csv"
    fi
    sweep_frequency="${FREQUENCY_MHZ:-8448}"
    if [[ -n "$BAND_SPLIT" ]]; then
        sweep_frequency=$(awk -v a="${HOLOGRAPHY_BAND%_*}" -v b="${HOLOGRAPHY_BAND#*_}" 'BEGIN{print (a+b)/2}')
    fi
    sweep_directions=(increasing decreasing)
    if awk -v a="$BEST_INCREASING_MS" -v b="$BEST_DECREASING_MS" 'BEGIN{exit !(a!=0 && b==0)}'; then
        sweep_directions=(increasing)
    elif awk -v a="$BEST_INCREASING_MS" -v b="$BEST_DECREASING_MS" 'BEGIN{exit !(a==0 && b!=0)}'; then
        sweep_directions=(decreasing)
    fi
    run_sweep_case() {
        local work="$1" lag_inc="$2" lag_dec="$3" input_file xml
        run mkdir -p "$work" || return 1
        run ln -s "$obs_abs/step_cor" "$work/step_cor" || return 1
        run ln -s "$obs_abs/$(basename "$SKD_FILE")" "$work/$(basename "$SKD_FILE")" || return 1
        for xml in "$obs_abs"/*_KL_X_step*.xml; do
            if [[ -f "$xml" ]]; then
                run ln -s "$xml" "$work/$(basename "$xml")" || return 1
            fi
        done
        run python3 "$PY_CORR_FRINGE" "$work" --only-frinZ --scan-lag-increasing-ms "$lag_inc" --scan-lag-decreasing-ms "$lag_dec" "${corr_fringe_common_opts[@]}" || return 1
        if [[ -n "$BAND_SPLIT" ]]; then
            run python3 "$PY_GROUP_UP" --input "$work" --prd "$PRD_FILE" "${group_up_common_opts[@]}" || return 1
            input_file="$work/beam_${HOLOGRAPHY_BAND}.txt"
        else
            input_file="$work/beam.txt"
            run python3 "$PY_GROUP_UP" --input "$work" --prd "$PRD_FILE" --output "$input_file" "${group_up_common_opts[@]}" || return 1
        fi
        # Only the nominal RMS is needed for each perturbation; avoid nested MC or slice suites.
        run python3 "$PY_HOLOGRAPHY" --input "$input_file" --output "$work/analysis" \
            --antenna "$ANTENNA" --scan-axis "$SCAN_AXIS" --on-length "$ON_LENGTH" --frequency-mhz "$sweep_frequency" \
            ${sweep_holography_opts[@]+"${sweep_holography_opts[@]}"} || return 1
    }
    sweep_holography_opts=()
    [[ "$EXCLUDE_CENTER_CROSSINGS" == "true" ]] && sweep_holography_opts+=(--exclude-center-crossings)
    [[ -n ${HOLOGRAPHY_ON_OPTS[0]+set} ]] && sweep_holography_opts+=("${HOLOGRAPHY_ON_OPTS[@]}")
    [[ -n "$CENTER_BLOCK_SIZE" ]] && sweep_holography_opts+=(--center-block-size "$CENTER_BLOCK_SIZE")
    [[ -n ${HOLOGRAPHY_ANALYSIS_OPTS[0]+set} ]] && sweep_holography_opts+=("${HOLOGRAPHY_ANALYSIS_OPTS[@]}")
    for direction in "${sweep_directions[@]}"; do
        for amplitude in "${LAG_SWEEP_MS[@]}"; do
            for delta in "-$amplitude" "$amplitude"; do
                lag_inc="$BEST_INCREASING_MS"; lag_dec="$BEST_DECREASING_MS"
                if [[ "$direction" == "increasing" ]]; then
                    lag_inc=$(awk -v a="$lag_inc" -v b="$delta" 'BEGIN{printf "%.12g", a+b}')
                else
                    lag_dec=$(awk -v a="$lag_dec" -v b="$delta" 'BEGIN{printf "%.12g", a+b}')
                fi
                work="$sweep_root/${direction}_${delta}ms"
                if run_sweep_case "$work" "$lag_inc" "$lag_dec"; then
                    case_status=completed
                else
                    case_status=failed
                    echo "[WARN] lag sweep case failed: $direction $delta ms" >&2
                fi
                if [[ "$DRY_RUN" != "true" ]]; then
                    printf '%s,%s,%s,%s,%s,%s\n' "$direction" "$delta" "$lag_inc" "$lag_dec" "$case_status" "$work/analysis/analysis_summary.csv" >> "$sweep_root/cases.csv"
                fi
            done
        done
    done
    if [[ "$DRY_RUN" != "true" ]]; then
        python3 - "$sweep_root" <<'PYEOF'
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root = Path(sys.argv[1])
table = pd.read_csv(root / 'cases.csv')
for index, row in table.iterrows():
    if row.status == 'completed':
        result = pd.read_csv(row.summary_path).iloc[0]
        table.loc[index, 'full_rms_mm'] = result.full_rms_mm
        table.loc[index, 'annulus_rms_mm'] = result.annulus_rms_mm
baseline = table.loc[table.direction == 'baseline'].iloc[0]
table['delta_rms_mm'] = table.full_rms_mm - baseline.full_rms_mm
table['delta_rms_percent'] = 100 * table.delta_rms_mm / baseline.full_rms_mm if baseline.full_rms_mm > 0 else np.nan
table.to_csv(root / 'lag_sweep_summary.csv', index=False)
fig, ax = plt.subplots(figsize=(8, 5))
for direction in ('increasing', 'decreasing'):
    series = table[(table.direction == direction) & (table.status == 'completed')]
    if len(series):
        series = pd.concat([series, table[table.direction == 'baseline']]).sort_values('delta_ms')
        ax.plot(series.delta_ms, series.full_rms_mm, 'o-', label=direction)
ax.axhline(baseline.full_rms_mm, color='k', ls='--')
ax.set(xlabel='Perturbation of fitted lag [ms]', ylabel='Full aperture RMS [mm]')
if any(line.get_label() in ('increasing', 'decreasing') for line in ax.lines): ax.legend()
fig.tight_layout()
fig.savefig(root / 'lag_sweep.png', dpi=150)
plt.close(fig)
PYEOF
        echo "[INFO] lag sensitivity: $sweep_root"
    fi
fi

echo "--- 全ステップが完了しました ---"
echo "最終beam    : $BEAM_FINAL_FILE"
echo "出力ディレクトリ: $OUTPUT_DIR"




