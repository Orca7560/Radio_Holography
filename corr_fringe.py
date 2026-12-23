#!/usr/bin/env python3
"""Forward-only integration-window correction.

Example:
  python corr_fringe_v5.py I25231Y --only-frinZ-freq --scan-half --scan-lag-ms -100

Negative lag moves integration boundaries earlier; positive lag moves them
later. Clip partial integrations to the available .cor data. For windows
entirely outside it, skip frinZ and write a zero field with Length=0 and
the nominal Epoch. Measured rows use the actual integration start.
COORDINATE_WINDOW comments retain the nominal coordinate window. With
output=100, length/skip units are 10 ms, not milliseconds.
"""
import sys
import glob
import subprocess
import os
import tempfile
from contextlib import contextmanager
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
import re
import math
from astropy.time import Time
import argparse

output = 1000  # xml ファイルの output 数
output_ON = 1 # ON の output 数
corr_step = 0.5 # offset のスキャン時間 (s)
DEFAULT_ON_LENGTH = 10.0  # XMLのON判定時間とON積分時間 [s]
skip_step = output * corr_step # fringe実行時のskipの間隔 (floatになる可能性あり)
scan_time = 41
skip_max = scan_time * output - skip_step # fringe実行時のskipの最大値

def run_external_command(command_list, capture=False):
    """外部コマンドを実行し、必要に応じて標準出力を返す"""
    if not capture:
        print(f"[INFO] 実行コマンド: {' '.join(command_list)}")
    try:
        result = subprocess.run(
            command_list, 
            check=True, 
            capture_output=capture, 
            text=True
        )
        if capture:
            return result.stdout
    except FileNotFoundError:
        print(f"[ERROR] コマンドが見つかりません: {command_list[0]}。")
        sys.exit(1)
    except subprocess.CalledProcessError as e:
        if command_list[0] == "frinZ":
            detail = (e.stderr or e.stdout or "").strip()
            raise ValueError(f"frinZ 終了コード {e.returncode}: {' '.join(command_list)}\n{detail}") from e
        print(f"[ERROR] コマンドの実行に失敗 (終了コード: {e.returncode}): {' '.join(command_list)}")
        if capture:
            return (e.stdout or "") + (e.stderr or "")
    return None

def parse_skd_schedule(skd_filename, include_positions=False):
    """SKDファイルを解析し、ON点とoffsetスキャンの時刻(datetime)リストを返す"""
    on_points = []
    offset_scans = []
    positions = []
    try:
        with open(skd_filename, 'r') as f:
            in_sked_section = False
            for line in f:
                line = line.strip()
                if not line or line.startswith('*'):
                    continue
                
                if line.startswith('$SKED'):
                    in_sked_section = True
                    continue
                elif line.startswith('$'):
                    in_sked_section = False
                    continue
                
                if in_sked_section:
                    parts = line.split()
                    if len(parts) >= 5:
                        time_str = parts[1]
                        time_str_clean = time_str.replace('.', '')
                        
                        if len(time_str_clean) >= 11 and time_str_clean.isdigit():
                            try:
                                az_off = float(parts[3])
                                el_off = float(parts[4])
                                
                                if '.' in time_str:
                                    main_time, frac_time = time_str.split('.')
                                    dt = datetime.strptime(main_time, '%y%j%H%M%S') + timedelta(milliseconds=float("0." + frac_time) * 1000)
                                else:
                                    dt = datetime.strptime(time_str, '%y%j%H%M%S')
                                
                                positions.append((dt, az_off, el_off))
                                if az_off == 0.0 and el_off == 0.0:
                                    on_points.append(dt)
                                else:
                                    offset_scans.append(dt)
                            except ValueError:
                                continue
    except Exception as e:
        print(f"[ERROR] SKDファイルの読み込み中にエラーが発生しました: {e}")
        
    if include_positions:
        return on_points, offset_scans, sorted(positions)
    return on_points, offset_scans


def infer_scan_direction(scan_start, positions, scan_axis="az", offset_scan_time=0.5):
    """Infer the direction on the selected axis for one contiguous raster leg.

    A fixed 41-second window can include the next row of a raster scan.  That
    row often runs in the opposite direction, so it must not be used for the
    direction of the current .cor scan.
    """
    if not positions:
        raise ValueError(f"{scan_start}: SKD座標がありません。")

    # XML epochs are whole seconds while SKD points may be spaced by 0.5 s.
    # Start from the closest commanded point, then follow only adjacent points
    # on the same cross-scan coordinate with the normal SKD sampling interval.
    primary, cross = (1, 2) if scan_axis == "az" else (2, 1)
    anchor = min(range(len(positions)),
                 key=lambda i: abs((positions[i][0] - scan_start).total_seconds()))
    max_gap = max(1.0, 2.1 * corr_step)
    directions = []

    def append_direction(left, right):
        gap = (right[0] - left[0]).total_seconds()
        if (gap <= 0.0 or gap > max_gap or
                not math.isclose(left[cross], right[cross], abs_tol=1e-6)):
            return False
        delta_axis = right[primary] - left[primary]
        if abs(delta_axis) <= 1e-6:
            return True
        direction = 1 if delta_axis > 0 else -1
        # Stop at a reversal even if two rows happen to share the same El.
        if directions and direction != directions[0]:
            return False
        directions.append(direction)
        return True

    index = anchor
    while index + 1 < len(positions) and append_direction(
            positions[index], positions[index + 1]):
        index += 1

    # At the final point of a row there may be no usable right neighbour.
    # In that case use the immediately preceding part of the same row.
    if not directions:
        index = anchor
        reverse_directions = []
        while index > 0:
            left, right = positions[index - 1], positions[index]
            gap = (right[0] - left[0]).total_seconds()
            if (gap <= 0.0 or gap > max_gap or
                    not math.isclose(left[cross], right[cross], abs_tol=1e-6)):
                break
            delta_axis = right[primary] - left[primary]
            if abs(delta_axis) > 1e-6:
                reverse_directions.append(1 if delta_axis > 0 else -1)
            index -= 1
        if reverse_directions:
            directions.append(reverse_directions[0])

    if directions:
        return directions[0]

    # Some XML processes begin at an ON/reposition point rather than at an
    # individual 0.5-s raster sample.  Select the closest valid *pair* in
    # the surrounding schedule, never an entire 41-s window, so a later
    # raster-row reversal cannot contaminate this decision.
    candidates = []
    for left, right in zip(positions, positions[1:]):
        gap = (right[0] - left[0]).total_seconds()
        if (gap <= 0.0 or gap > max_gap or
                not math.isclose(left[cross], right[cross], abs_tol=1e-6)):
            continue
        delta_axis = right[primary] - left[primary]
        if abs(delta_axis) <= 1e-6:
            continue
        midpoint = left[0] + (right[0] - left[0]) / 2
        distance = abs((midpoint - scan_start).total_seconds())
        candidates.append((distance, 1 if delta_axis > 0 else -1))

    if candidates:
        candidates.sort(key=lambda item: item[0])
        return candidates[0][1]

    raise ValueError(
        f"{scan_start}: SKDから{scan_axis.title()}走査方向を判定できません。"
        f"連続する同一{'El' if scan_axis == 'az' else 'Az'}の{scan_axis.title()}座標がSKDに必要です。"
    )


def lag_to_units(lag_ms, scan_half=False):
    """Convert milliseconds to integer frinZ length/skip units."""
    units = lag_ms * output / 1000.0
    if not math.isfinite(units):
        raise ValueError("--scan-lag-ms には有限の数値を指定してください。")
    if not math.isclose(units, round(units), abs_tol=1e-8):
        raise ValueError(f"--scan-lag-ms は {1000.0 / output:g} ms刻みで指定してください。")
    return int(round(units))


def apply_scan_lag(tasks, lag_ms, total_length):
    """Move boundaries, keep nominal timestamps and clip to available data.

    -100 ms at 100 samples/s:
      (skip,length) (0,25),(25,50),(75,50),... -> (0,15),(15,50),(65,50),...
    Keep the original row and coordinate window even for zero exposure.
    """
    units = lag_to_units(lag_ms)
    adjusted = []
    for task in tasks:
        nominal_skip = task['skip']
        start = max(nominal_skip + units, 0.0)
        end = min(nominal_skip + task['length'] + units, total_length)
        zero_fill = round(end - start) < 1
        adjusted.append(dict(task, skip=nominal_skip if zero_fill else start,
                             length=0.0 if zero_fill else end - start, zero_fill=zero_fill,
                             nominal_skip=nominal_skip,
                             nominal_length=task['length']))
    if not adjusted:
        raise ValueError("ラグ補正後に実行可能な積分区間が残りません。")
    return adjusted

# processorの引数を追加し、fringeかfrinZかでパースを分ける
def parse_fringe_output(output_str, use_freq=False, processor="fringe"):
    """fringeまたはfrinZの標準出力を解析し、辞書として返す"""
    if not output_str:
        return None

    for line in output_str.splitlines():
        if line.startswith('#'): continue
        if re.match(r'^\s*\d{4}/\d{3}', line):
            parts = line.split()
            try:
                if use_freq:
                    if processor == "frinZ" and len(parts) >= 21:
                        data = {
                            "epoch": parts[0] + " " + parts[1],
                            "label": parts[2],
                            "source": parts[3],
                            "length": float(parts[4]),
                            "amp": float(parts[5]),
                            "snr": float(parts[6]),
                            "phase": float(parts[7]),
                            "frequency": float(parts[8]),
                            "noise_level": float(parts[9]),
                            "res_rate": float(parts[10]),
                            "x_az": float(parts[11]),
                            "x_el": float(parts[12]),
                            "x_h": float(parts[13]),
                            "y_az": float(parts[14]),
                            "y_el": float(parts[15]),
                            "y_h": float(parts[16]),
                            "mjd": float(parts[17]),
                            "rfi": parts[18],
                            "bp": parts[19],
                            "acf": parts[20],
                        }
                        return data
                    elif processor == "fringe" and len(parts) >= 20:
                        amp = float(parts[5])
                        snr = float(parts[6])
                        # Noise-level が出力されないため計算
                        noise_level = (amp / snr) if snr != 0 else 0.0
                        
                        epoch_str = parts[0] + " " + parts[1]
                        epoch_for_astropy = epoch_str.replace(" ", ":", 1).replace("/", ":", 1)
                        try:
                            mjd = Time(epoch_for_astropy, format='yday', scale='utc').mjd
                        except:
                            mjd = 0.0

                        data = {
                            "epoch": epoch_str,
                            "label": parts[2],
                            "source": parts[3],
                            "length": float(parts[4]),
                            "amp": amp,
                            "snr": snr,
                            "phase": float(parts[7]),
                            "frequency": float(parts[8]),
                            "noise_level": noise_level,
                            "res_rate": float(parts[9]),
                            "x_az": float(parts[10]),
                            "x_el": float(parts[11]),
                            "x_h": float(parts[12]),
                            "y_az": float(parts[13]),
                            "y_el": float(parts[14]),
                            "y_h": float(parts[15]),
                            "mjd": mjd,
                            "rfi": "-",
                            "bp": "-",
                            "acf": "-",
                        }
                        return data
                else:
                    if len(parts) >= 17:
                        data = {
                            "epoch": parts[0] + " " + parts[1],
                            "label": parts[2],
                            "source": parts[3],
                            "length": float(parts[4]),
                            "amp": float(parts[5])/100.0,
                            "snr": float(parts[6]),
                            "phase": float(parts[7]),
                            "res_delay": float(parts[9]),
                            "res_rate": float(parts[10]),
                            "x_az": float(parts[11]),
                            "x_el": float(parts[12]),
                            "x_h": float(parts[13]),
                            "y_az": float(parts[14]),
                            "y_el": float(parts[15]),
                            "y_h": float(parts[16]),
                        }
                        if len(parts) >= 20:
                           data["amp"] = float(parts[5])
                           data["res_delay"] = float(parts[8])
                           data["res_rate"] = float(parts[9])

                        return data
            except (ValueError, IndexError):
                continue
    return None

def run_gico3_steps(step_xml_files, cpu=None):
    """gico3の処理を実行する"""
    print("--- ステップ1: gico3の処理を開始します ---")
    for xml_file in step_xml_files:
        gico3_command = ["gico3", "--schedule", xml_file, "--raw-file", "./raw", "--cor-file", "./step_cor"]
        
        if cpu is not None:
            gico3_command.extend(["--cpu", str(cpu)])
            
        run_external_command(gico3_command)
    print("--- ステップ1: gico3の処理が完了しました ---\n")

def xml_scan_duration(scan):
    """Return the usable XML process duration (length - skip), in seconds."""
    length_node, skip_node = scan.find('length'), scan.find('skip')
    if length_node is None or skip_node is None:
        raise ValueError("XML processにはlengthとskipが必要です。")
    length, skip = float(length_node.text), float(skip_node.text)
    if not math.isfinite(length) or not math.isfinite(skip) or skip < 0 or length <= skip:
        raise ValueError("XML processのlength/skipは有限値で、0 <= skip < lengthが必要です。")
    return length - skip


def is_on_scan(scan, on_length=DEFAULT_ON_LENGTH):
    """Classify using XML only; neither SKD coordinates nor labels are used."""
    return math.isclose(xml_scan_duration(scan), on_length, rel_tol=0.0, abs_tol=1e-9)


def scan_padding_seconds(scan):
    """Recognize legacy 41 s and symmetric 43 s correlation windows."""
    duration = xml_scan_duration(scan)
    for padding in (0, 1):
        if math.isclose(duration, scan_time + 2 * padding, abs_tol=1e-9):
            return padding
    raise ValueError(f"未対応のoffset XML期間: {duration:g} s（41 sまたは43 sが必要です）。")


def can_center_raster(duration, step, scan_half):
    """Centered windows must land on whole samples and span exactly 40 seconds."""
    half_width = duration * output / (4 if scan_half else 2)
    return (0 < step <= duration <= 1.0
            and math.isclose(round(40 / step) * step, 40, abs_tol=1e-8)
            and math.isclose(round(step * output), step * output, abs_tol=1e-7)
            and math.isclose(round(half_width), half_width, abs_tol=1e-7))


def offset_tasks_for_scan(scan, offset_scan_time, offset_step_time=None,
                          scan_half=False, lag_ms=0.0, *, centered_raster=False):
    """Use a centered 40 s traverse with 0.5 s margins to sample both endpoints."""
    padding = scan_padding_seconds(scan)
    if padding or centered_raster:
        step = offset_scan_time if offset_step_time is None else offset_step_time
        if not can_center_raster(offset_scan_time, step, scan_half):
            raise ValueError("中心格子では積分時間は1秒以下、開始刻みは積分時間以下で40秒を割り切り、"
                             "積分窓が相関出力の時間分解能に一致する必要があります。")
        intervals = round(40 / step)
        tasks = []
        for i in range(intervals + 1):
            duration = offset_scan_time / 2 if scan_half and i in (0, intervals) else offset_scan_time
            # Physical target grid: -60 to +60 at 3 arcmin/s, centered in 41 s.
            start = 0.5 + i * step - duration / 2
            skip_samples, length_samples = start * output, duration * output
            tasks.append({'skip': float(round(skip_samples)), 'length': float(round(length_samples))})
    else:
        tasks = make_offset_tasks(offset_scan_time, offset_step_time, scan_half)
    for task in tasks:
        task['skip'] += padding * output
    adjusted = apply_scan_lag(tasks, lag_ms, xml_scan_duration(scan) * output)
    if padding or centered_raster:
        for task in adjusted:
            task['centered_raster'] = True
    return adjusted


def make_offset_tasks(offset_scan_time, offset_step_time=None, scan_half=False):
    """Build integration windows in output-sample units; retain legacy defaults."""
    length = float(offset_scan_time * output)
    step = length if offset_step_time is None else float(offset_step_time * output)
    total = float(scan_time * output)
    if not math.isfinite(step) or step < 1 or step > length:
        raise ValueError("開始時刻の刻みは出力の時間分解能以上、積分時間以下にしてください。")
    tasks = []
    if scan_half:
        half = length / 2.0  # Existing trailing half integration.
        first_half = float(math.floor(step / 2.0 if offset_step_time is not None else half))
        if first_half < 1:
            raise ValueError("先頭の半分積分が出力の時間分解能より短すぎます。")
        tasks.append({'length': first_half, 'skip': 0.0})
        start = first_half
        if offset_step_time is None:
            # Keep the original edge/remainder treatment when no step is given.
            while start + length <= total + 1e-9:
                tasks.append({'length': length, 'skip': start})
                start += length
            remainder = total - start
            if remainder > 0.1:
                tasks.append({'length': remainder, 'skip': start})
        else:
            # Interior windows keep their full integration length. Anchor the
            # final full window and half window to the end of the scan.
            last_full_start = total - half - length
            while start <= last_full_start + 1e-9:
                tasks.append({'length': length, 'skip': start})
                start += step
            if last_full_start >= first_half and not math.isclose(
                    tasks[-1]['skip'], last_full_start, abs_tol=1e-9):
                tasks.append({'length': length, 'skip': last_full_start})
            if last_full_start < first_half:
                tasks.append({'length': length, 'skip': min(first_half, total - length)})
            tasks.append({'length': half, 'skip': total - half})
    else:
        index = 0
        while index * step + length <= total + 1e-9:
            tasks.append({'length': length, 'skip': index * step})
            index += 1
    if scan_half:
        # Integer sample counts: floor the leading window, ceil the trailing
        # one and anchor it to the scan end so rounding cannot overrun data.
        tasks[-1]['length'] = float(math.ceil(tasks[-1]['length']))
        tasks[-1]['skip'] = total - tasks[-1]['length']
    return tasks


def frinz_batches(tasks, scan_half):
    """Group contiguous equal-length integrations and retain their row indices."""
    batches = []
    # Overlapping windows can form interleaved loops. For example, 500 ms
    # integrations every 125 ms form four sequences with a 500 ms stride.
    next_window = {}
    for index, task in enumerate(tasks):
        if task.get("zero_fill"):
            continue
        start = round(task["skip"])
        length = round(task["length"])
        if length < 1:
            raise ValueError(f"frinZの積分長が1サンプル未満です (skip={start})。")
        if scan_half and index in (0, len(tasks) - 1):
            batches.append([index])
            continue
        batch = next_window.pop((start, length), None)
        if batch is None:
            batch = []
            batches.append(batch)
        batch.append(index)
        next_window[start + length, length] = batch
    return batches


def run_integrations(cor_file, tasks, processor, use_freq, quick, rfi, scan_half):
    """Run each frinZ loop once and restore the planned integration order."""
    if processor == "frinZ":
        batches = frinz_batches(tasks, scan_half)
    else:
        batches = [[i] for i in range(len(tasks))]
    results = [None] * len(tasks)
    for batch in batches:
        first = tasks[batch[0]]
        length = round(first["length"])
        start = round(first["skip"])
        command = [processor, "--in", cor_file, "--length", str(length)]
        if start or processor == "fringe":
            command.extend(["--skip", str(start)])
        if len(batch) > 1:
            command.extend(["--loop", str(len(batch))])
        if rfi is not None:
            command.extend(["--rfi", rfi])
        if use_freq:
            command.append("--freq")
        if quick:
            command.append("--quick")
        print(command)
        stdout = run_external_command(command, capture=True)
        if processor == "fringe":
            results[batch[0]] = parse_fringe_output(stdout, use_freq, processor)
            continue

        rows = []
        for line in stdout.splitlines():
            row = parse_fringe_output(line, use_freq, processor)
            if row is not None:
                rows.append(row)
        if len(rows) != len(batch):
            raise ValueError(f"{cor_file}: frinZの結果行数が一致しません "
                             f"(skip={start}, length={length}, 期待={len(batch)}, 実際={len(rows)})。")
        for index, row in zip(batch, rows):
            results[index] = row
    return results


@contextmanager
def fringe_result_file(path):
    """Publish a complete XML result only after all loops have succeeded."""
    with tempfile.TemporaryDirectory(dir=os.path.dirname(path)) as directory:
        temporary = os.path.join(directory, os.path.basename(path))
        with open(temporary, "w") as stream:
            yield stream
        os.replace(temporary, path)


def run_fringe_steps(step_xml_files, processor="fringe", use_freq_format=False,
                     add_quick_opt=False, bandscythe_only=False, scan_half=False,
                     scan_lag_ms=0.0, band=None,
                     scan_positions=None, forward_direction="increasing",
                     scan_lag_increasing_ms=None, scan_lag_decreasing_ms=None,
                     scan_axis="az", offset_scan_time=0.5, on_length=DEFAULT_ON_LENGTH,
                     offset_step_time=None, rfi=None):
    """fringeまたはfrinZの処理を実行し、結果を整形・保存する。"""
    if rfi is not None and processor != "frinZ":
        raise ValueError("--rfi はfrinZ処理でのみ使用できます。")
    if not math.isfinite(offset_scan_time) or not 0 < offset_scan_time <= scan_time:
        raise ValueError(f"offsetスキャン積分時間は0より大きく{scan_time}秒以下にしてください。")
    if not math.isfinite(on_length) or on_length <= 0 or round(output * on_length) < 1:
        raise ValueError("ON判定・積分時間は有限の正の秒数で、出力の時間分解能以上にしてください。")
    skip_step = output * offset_scan_time
    skip_max = scan_time * output - skip_step
    if round(skip_step / (2 if scan_half else 1)) < 1:
        raise ValueError("offsetスキャン積分時間が出力の時間分解能より短すぎます。")
    processor_name = "fringe" if processor == "fringe" else "frinZ.py"
    band_label = f" [{band}]" if band else ""
    print(f"--- ステップ2: {processor_name}を実行し、結果を整形・保存します{band_label} ---")
    output_dir = f"fringe_results_{band}" if band else "fringe_results"
    
    # 画像の実行履歴に合わせてディレクトリ名を修正している場合は適宜変更してください
    cor_base_dir = f"./step_cor/{band}" if band else "./step_cor"
    scan_positions = scan_positions or []
    forward_sign = 1 if forward_direction == "increasing" else -1
    if scan_lag_increasing_ms is None and scan_lag_decreasing_ms is None:
        # Legacy option: apply one lag to the selected forward direction.
        direction_lags = {forward_sign: scan_lag_ms, -forward_sign: 0.0}
    else:
        direction_lags = {1: scan_lag_increasing_ms or 0.0,
                          -1: scan_lag_decreasing_ms or 0.0}
    apply_lags = any(lag != 0 for lag in direction_lags.values())

    # Validate every direction before overwriting any results or invoking frinZ.
    directions = {}
    center_legacy = False
    if apply_lags:
        if processor != "frinZ":
            raise ValueError("走査ラグ補正はfrinZ処理でのみ使用できます。")
        for lag in direction_lags.values():
            lag_to_units(lag, scan_half)
        if not scan_positions:
            raise ValueError("往復を判定するため、Az/El座標を含むSKDファイルが必要です。")
        for xml_file in step_xml_files:
            root = ET.parse(xml_file).getroot()
            for scan in root.findall('process'):
                start = datetime.strptime(scan.find('epoch').text.strip(), '%Y/%j %H:%M:%S')
                start += timedelta(seconds=float(scan.find('skip').text))
                if not is_on_scan(scan, on_length):
                    padding = scan_padding_seconds(scan)
                    nominal_start = start + timedelta(seconds=padding)
                    directions[start] = infer_scan_direction(nominal_start, scan_positions, scan_axis)
                    # Validate shifted windows before opening any output files.
                    planned = offset_tasks_for_scan(scan, offset_scan_time, offset_step_time,
                                                    scan_half, direction_lags[directions[start]])
                    # A legacy 41 s loop has extra edge samples. When a lag loses
                    # an edge, use the same ±60' grid for BOTH scan directions.
                    step = offset_step_time if offset_step_time is not None else offset_scan_time
                    if (not padding and not center_legacy and any(t['zero_fill'] for t in planned)
                            and can_center_raster(offset_scan_time, step, scan_half)):
                        center_legacy = True
                        print("[INFO] 41秒XMLの範囲外補正: 往復とも±60′の中心格子を使用します。")
        for direction, lag in direction_lags.items():
            if lag != 0 and direction not in directions.values():
                raise ValueError(f"{scan_axis.title()}方向 {direction:+d} のスキャンがありません。SKDを確認してください。")

    os.makedirs(output_dir, exist_ok=True)

    def write_log_line(f_obj, fringe_data, use_freq):
        # Five decimal places in MJD quantize adjacent rows to 0.864 s.
        mjd_digits = 10 if processor == "frinZ" else 5
        if use_freq:
            line = (
                f" {fringe_data['epoch']:<21} {fringe_data['label']:>6} {fringe_data['source']:>6} "
                f"{fringe_data['length']:>9.6f} {fringe_data['amp']:>12.6f} {fringe_data['snr']:>8.1f} "
                f"{fringe_data['phase']:>12.3f} {fringe_data['frequency']:>+12.7f} {fringe_data['noise_level']:>10.6f} "
                f"{fringe_data['res_rate']:>+10.6f} {fringe_data['x_az']:>7.3f} {fringe_data['x_el']:>7.3f} {fringe_data['x_h']:>7.3f} "
                f"{fringe_data['y_az']:>8.3f} {fringe_data['y_el']:>7.3f} {fringe_data['y_h']:>7.3f}  {fringe_data['mjd']:>11.{mjd_digits}f}   "
                f"{fringe_data['rfi']:>1}              {fringe_data['bp']} {fringe_data['acf']}\n"
            )
            f_obj.write(line)
        else:
            noise_level = (fringe_data['amp'] / fringe_data['snr']) if fringe_data['snr'] != 0 else 0
            epoch_for_astropy = fringe_data['epoch'].replace(" ", ":", 1).replace("/", ":", 1)
            mjd = Time(epoch_for_astropy, format='yday', scale='utc').mjd

            line = (
                f"{fringe_data['epoch']:<22} {fringe_data['label']:>5} {fringe_data['source']:>9} "
                f"{fringe_data['length']:>10.5f} {fringe_data['amp']*100:>10.6f} {fringe_data['snr']:>7.1f} "
                f"{fringe_data['phase']:>+8.3f} {noise_level*100:>13.6f} {fringe_data['res_delay']:>15.2f} "
                f"{fringe_data['res_rate']:>13.6f} {fringe_data['x_az']:>10.3f} {fringe_data['x_el']:>7.3f} "
                f"{fringe_data['x_h']:>8.3f} {fringe_data['y_az']:>10.3f} {fringe_data['y_el']:>7.3f} "
                f"{fringe_data['y_h']:>8.3f} {mjd:>12.{mjd_digits}f}\n"
            )
            f_obj.write(line)

    for xml_file in step_xml_files:
        print(f"[INFO] 解析中のXMLファイル: {xml_file}")
        try:
            tree = ET.parse(xml_file)
            root = tree.getroot()
            
            scans = root.findall('process')
            stream_info = root.find('stream')
            station_info = {s.get('key'): s.find('name').text for s in root.findall('station')}
            
            base_name = os.path.splitext(os.path.basename(xml_file))[0]
            output_txt_file = os.path.join(output_dir, f"{base_name}_fringe_output.txt")
            
            with fringe_result_file(output_txt_file) as f:
                if use_freq_format:
                    header = (
                        f"#*******************************************************************************************************************************************************************************************************************\n"
                        f"#      Epoch         Label    Source     Length    Amp      SNR     Phase     Frequency     Noise-level      Res-Rate            {station_info.get('K', 'X')}-azel             {station_info.get('L', 'Y')}-azel        MJD        RFI        BP    ACF\n"
                        f"#                                        [s]       [%]              [deg]       [MHz]       1-sigma[%]        [Hz]        az[deg]  el[deg]  hgt[m]   az[deg]  el[deg]  hgt[m]              [MHz]      [T/F] [T/F]\n"
                        f"#*******************************************************************************************************************************************************************************************************************\n"
                    )
                else:
                    header = (
                        f"#****************************************************************************************************************************************************************************************************\n"
                        f"#      Epoch         Label     Source      Length      Amp        SNR     Phase     Noise-level      Res-Delay     Res-Rate            {station_info.get('K', 'X')}-azel               {station_info.get('L', 'Y')}-azel              MJD  \n"
                        f"#year/doy hh:mm:ss.ss                       [s]        [%]                [deg]     1-sigma[%]       [sample]        [Hz]      az[deg]  el[deg]  height[m]   az[deg]   el[deg]  height[m]          \n"
                        f"#****************************************************************************************************************************************************************************************************\n"
                    )
                f.write(header)

                for scan in scans:
                    epoch_str = scan.find('epoch').text.strip()
                    xml_skip_sec = float(scan.find('skip').text)
                    label = stream_info.find('label').text.strip()

                    base_datetime = datetime.strptime(epoch_str, '%Y/%j %H:%M:%S')
                    scan_start_datetime = base_datetime + timedelta(seconds=xml_skip_sec)
                    timestamp_for_file = scan_start_datetime.strftime('%Y%j%H%M%S')
                    
                    if bandscythe_only:
                        cor_pattern = f"{cor_base_dir}/YAMAGU32_YAMAGU34_{timestamp_for_file}_{label}*bandscythe.cor"
                    else:
                        cor_pattern = f"{cor_base_dir}/YAMAGU32_YAMAGU34_{timestamp_for_file}_{label}.cor"
                    
                    cor_files = glob.glob(cor_pattern)

                    if not cor_files:
                        print(f"  [WARN] 対応する.corファイルが見つかりません: {cor_pattern}")
                        continue
                    
                    cor_file = cor_files[0]
                    
                    is_on_point = is_on_scan(scan, on_length)
                    is_offset = not is_on_point
                    
                    tasks = []
                    if is_on_point:
                        print(f"  [INFO] ON点として処理します: {timestamp_for_file} (XML length-skip={xml_scan_duration(scan):g} s)")
                        tasks.append({'length': float(output * on_length), 'skip': 0.0})
                        
                    elif is_offset:
                        print(f"  [INFO] offsetスキャンとして処理します: {timestamp_for_file} (XML length-skip={xml_scan_duration(scan):g} s)")
                        tasks = offset_tasks_for_scan(
                            scan, offset_scan_time, offset_step_time,
                            scan_half=(processor == "frinZ" and scan_half),
                            lag_ms=direction_lags[directions[scan_start_datetime]] if apply_lags else 0.0,
                            centered_raster=center_legacy)

                    if is_offset and apply_lags:
                        direction = directions[scan_start_datetime]
                        lag_ms = direction_lags[direction]
                        if lag_ms != 0:
                            skipped = sum(task['zero_fill'] for task in tasks)
                            clipped = sum(0 < task['length'] < task['nominal_length'] for task in tasks)
                            print(f"  [INFO] {scan_axis.title()}方向 {direction:+d} を {lag_ms:+g} ms補正: "
                                  f"全{len(tasks)}点、短縮積分{clipped}点、範囲外のゼロ埋め{skipped}点。")
                        else:
                            print(f"  [INFO] {scan_axis.title()}方向 {direction:+d} のラグは0 msです。")

                    results = run_integrations(cor_file, tasks, processor, use_freq_format,
                                               add_quick_opt, rfi, scan_half and is_offset)
                    for task, fringe_data in zip(tasks, results):
                        if task.get('zero_fill'):
                            # A zero exposure is a fixed grid value, never a measured ON point.
                            fringe_data = dict(
                                label=label, source=scan.findtext('object', '').strip() or 'UNKNOWN',
                                amp=0.0, snr=0.0, phase=0.0, frequency=0.0, noise_level=0.0,
                                res_delay=0.0, res_rate=0.0, x_az=0.0, x_el=0.0, x_h=0.0,
                                y_az=0.0, y_el=0.0, y_h=0.0, rfi=0, bp='F', acf='F')
                        elif fringe_data is None:
                            print(f"  [WARN] {cor_file} (skip={task['skip']}) の結果を解析できませんでした。")
                            continue
                        if processor == "frinZ":
                            if apply_lags or task.get('centered_raster'):
                                nominal_skip = task.get('nominal_skip', task['skip'])
                                nominal_length = task.get('nominal_length', task['length'])
                                coordinate_epoch = scan_start_datetime + timedelta(seconds=nominal_skip / output)
                                mode = '|centered-raster' if task.get('centered_raster') else ''
                                f.write(f"# COORDINATE_WINDOW {coordinate_epoch:%Y/%j %H:%M:%S.%f}|{nominal_length / output:.6f}{mode}\n")
                            # frinZ truncates sub-seconds. The skip for each row is
                            # the loop start plus the samples already integrated.
                            output_time = scan_start_datetime + timedelta(seconds=round(task['skip']) / output)
                            fringe_data['length'] = round(task['length']) / output
                            fringe_data['epoch'] = output_time.strftime('%Y/%j %H:%M:%S.%f')
                            if use_freq_format:
                                fringe_data['mjd'] = Time(output_time, scale='utc').mjd
                        write_log_line(f, fringe_data, use_freq_format)
            print(f"  [SUCCESS] 結果を {output_txt_file} に保存しました。\n")
        except (ET.ParseError, AttributeError, ValueError) as e:
            raise ValueError(f"XML処理中にエラー: {xml_file} ({e})") from e


def main():
    parser = argparse.ArgumentParser(
        description="gico3とfringe/frinZの処理を実行するスクリプト。",
        epilog=(
            "実行例:\n"
            "  python corr_fringe.py I25231Y --only-frinZ --on-length 10 --offset-scan-time 0.5\n"
            "  python corr_fringe.py I25231Y --only-frinZ --offset-scan-time 1.0\n"
            "  python corr_fringe.py I25231Y --only-frinZ --rfi 0,256\n"
            "  python corr_fringe.py I25231Y --only-frinZ --offset-scan-time 0.5 --offset-step-time 0.125 --scan-half\n"
            "  python corr_fringe_v6.py I25231Y --only-corr\n"
            "  python corr_fringe_v6.py I25231Y --only-fringe\n"
            "  python corr_fringe_v6.py I25231Y --only-frinZ-freq --scan-half\n"
            "  python corr_fringe.py I25231Y --only-frinZ-freq --scan-half "
            "--scan-lag-increasing-ms -100 --scan-lag-decreasing-ms 80\n"
            "  python corr_fringe_v6.py I25231Y --only-fringe-freq --band-split 8\n\n"
            "obs_code ディレクトリに移動して処理します。--only-* を何も指定しない"
            "場合はgico3処理とfringe処理の両方を実行します。\n"
            "方向別ラグは --only-frinZ / --only-frinZ-freq 使用時のみ有効です。"
            "座標は補正前の積分窓で決定します。部分的に重なる窓は短縮積分し、"
            "完全に範囲外の窓はfrinZを省略してゼロ埋めします（Length=0、Epochは補正前）。\n"
            "gico3, fringe, frinZ の各コマンドにPATHが通っている必要があります。"
        ),
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("obs_code", help="観測コード (例: I25231Y)")
    
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--only-corr", action="store_true", help="gico3の処理のみ実行します。")
    group.add_argument("--only-fringe", action="store_true", help="gico3の処理とfringe処理を実行します。")
    group.add_argument("--only-frinZ", action="store_true", help="frinZを実行し、連続する同じ積分長の区間を--loopでまとめます。")
    group.add_argument("--only-frinZ-freq", action="store_true", help="frinZ --freqを実行し、連続する同じ積分長の区間を--loopでまとめます。")
    group.add_argument("--only-fringe-freq", action="store_true", help="gico3の処理とfringe(--quick, --freq)処理を実行します。bandscythe.corのみ対象。")
    
    parser.add_argument("--band-split", type=int, metavar="DIVISIONS",
                        help="8192-8704MHzを指定した分割数で処理します。512の約数(1, 2, 4, 8...)を指定してください。")
    
    parser.add_argument("--on-length", type=float, default=DEFAULT_ON_LENGTH, metavar="SEC",
                        help="XMLのlength-skipがこの秒数ならON点と判定し、同じ秒数で積分する（既定: 10）。それ以外はoffset。")
    parser.add_argument("--offset-scan-time", type=float, default=0.5, metavar="SEC",
                        help="OFF点のスキャン積分時間 [s]（既定: 0.5）。未指定の開始刻みも同じ値。ON積分時間は--on-length。")
    parser.add_argument("--offset-step-time", type=float, default=None, metavar="SEC",
                        help="offset積分の開始時刻の刻み [s]。既定は--offset-scan-timeと同じ。積分時間以下で指定。--scan-halfと併用可。ON積分は変更しない。")
    parser.add_argument("--cpu", type=int, help="gico3実行時のCPUコア数 (例: --cpu 10)")
    parser.add_argument("--rfi", metavar="CHANNELS",
                        help="frinZに --rfi CHANNELS としてそのまま渡すRFIカット指定（例: --rfi 0,256）。--only-frinZ / --only-frinZ-freq用。")
    parser.add_argument(
        "--scan-half", action="store_true",
        help="frinZのoffset走査の先頭・末尾を半分積分にする。--offset-step-time併用時、先頭は開始刻みの半分、末尾は積分時間の半分。先頭は切り捨て、末尾は切り上げ。未併用時は従来の端点処理。"
    )
    parser.add_argument(
        "--scan-lag-ms", type=float, default=0.0, metavar="MS",
        help="従来方式: --forward-direction で選んだ方向だけ積分境界をずらす [ms]。方向別オプションと併用不可。"
    )
    parser.add_argument(
        "--scan-lag-increasing-ms", type=float, default=None, metavar="MS",
        help="Az増加方向のfrinZ積分境界をMS msずらす。負=前、正=後。未指定は0 ms。1 ms刻み。"
    )
    parser.add_argument(
        "--scan-lag-decreasing-ms", type=float, default=None, metavar="MS",
        help="Az減少方向のfrinZ積分境界をMS msずらす。負=前、正=後。未指定は0 ms。1 ms刻み。"
    )
    parser.add_argument(
        "--forward-direction", choices=("increasing", "decreasing"), default="increasing",
        help="往路の走査軸方向。increasing=増加（既定）、decreasing=減少。SKD座標から判定します。"
    )
    parser.add_argument("--scan-axis", choices=("az", "el"), default="az",
                        help="走査で変化する軸（既定: az）。")
    parser.add_argument(
        "--skd", metavar="FILE",
        help="使用するSKDファイル名。複数の .skd がある場合は指定してください。"
    )
    
    if len(sys.argv) == 1:
        parser.print_help()
        sys.exit(1)
    args = parser.parse_args()
    if args.rfi is not None:
        if not args.rfi.strip():
            parser.error("--rfi にはRFIカット指定が必要です（例: 0,256）。")
        if not (args.only_frinZ or args.only_frinZ_freq):
            parser.error("--rfi は --only-frinZ または --only-frinZ-freq と併用してください。")
    if not math.isfinite(args.offset_scan_time) or not 0 < args.offset_scan_time <= scan_time:
        parser.error(f"--offset-scan-time は0より大きく{scan_time}秒以下にしてください。")
    if round(args.offset_scan_time * output / (2 if args.scan_half else 1)) < 1:
        parser.error("--offset-scan-time が出力の時間分解能より短すぎます。")
    if not math.isfinite(args.on_length) or args.on_length <= 0 or round(args.on_length * output) < 1:
        parser.error("--on-length は有限の正の秒数で、出力の時間分解能以上にしてください。")
    if args.offset_step_time is not None:
        if (not math.isfinite(args.offset_step_time) or
                args.offset_step_time * output < 1 or
                args.offset_step_time > args.offset_scan_time):
            parser.error("--offset-step-time は出力の時間分解能以上、--offset-scan-time 以下の有限の秒数にしてください。")
    if args.scan_half and args.offset_step_time is not None and math.floor(args.offset_step_time * output / 2.0) < 1:
        parser.error("--scan-half の先頭積分（--offset-step-time の半分）が出力の時間分解能より短すぎます。")
    obs_code = args.obs_code
    if args.scan_lag_ms != 0 and (
        args.scan_lag_increasing_ms is not None or
        args.scan_lag_decreasing_ms is not None
    ):
        parser.error("--scan-lag-ms と方向別のラグオプションは併用できません。")
    try:
        for lag in (args.scan_lag_ms, args.scan_lag_increasing_ms,
                    args.scan_lag_decreasing_ms):
            if lag is not None:
                lag_to_units(lag, args.scan_half)
    except ValueError as e:
        parser.error(str(e))
    has_lag = any(lag not in (None, 0) for lag in (
        args.scan_lag_ms, args.scan_lag_increasing_ms,
        args.scan_lag_decreasing_ms))
    if has_lag and not (args.only_frinZ or args.only_frinZ_freq):
        parser.error("走査ラグ補正は --only-frinZ または --only-frinZ-freq と併用してください。")

    try:
        os.chdir(obs_code)
        print(f"[INFO] '{obs_code}' ディレクトリに移動しました。\n")
    except FileNotFoundError:
        print(f"[ERROR] ディレクトリ '{obs_code}' が見つかりません。")
        sys.exit(1)

    # ON判定はXMLのみ。SKDはラグ補正時の走査方向判定にのみ使用する。
    scan_positions = []
    if has_lag:
        if args.skd:
            if not os.path.isfile(args.skd):
                parser.error(f"--skd で指定したファイルが見つかりません: {args.skd}")
            skd_files = [args.skd]
        else:
            skd_files = glob.glob('*.skd')
        if skd_files:
            skd_file = skd_files[0]
            print(f"[INFO] SKD '{skd_file}' を走査方向判定に使用します（ON判定には使用しません）。")
            if len(skd_files) > 1:
                print(f"[WARN] 複数のSKDがあります。'{skd_file}' を使用します。")
            _, _, scan_positions = parse_skd_schedule(skd_file, include_positions=True)
        if not scan_positions:
            parser.error("走査方向判定用のSKD座標がありません。ラグを適用できません。")
    print(f"[INFO] ON判定: XML length-skip = {args.on_length:g} s。その他はoffset。")

    # 2. XMLファイルの取得
    all_step_files = glob.glob('*_KL_X_step*.xml')
    step_xml_files = sorted([f for f in all_step_files if '_fringe_search' not in f])

    if not step_xml_files:
        print("[WARN] 対象の step*.xml ファイルが見つかりませんでした。")
        return

    # 3. 実行処理
    run_corr = not (args.only_fringe or args.only_frinZ or args.only_frinZ_freq or args.only_fringe_freq)
    run_process = not args.only_corr

    if run_corr:
        run_gico3_steps(step_xml_files, cpu=args.cpu)

    if run_process:
        if args.only_frinZ or args.only_frinZ_freq:
            processor_type = "frinZ"
        else:
            processor_type = "fringe"
            
        use_freq_flag = args.only_frinZ_freq or args.only_fringe_freq
        add_quick_flag = args.only_fringe_freq
        bandscythe_only_flag = args.only_fringe_freq
        
        if args.band_split is not None:
            divisions = args.band_split
            if divisions <= 0 or 512 % divisions != 0:
                print(f"[ERROR] 全帯域幅 512MHz を {divisions} で割り切ることができません。")
                print("ヒント: 512の約数（1, 2, 4, 8, 16, 32, 64, 128, 256, 512）を指定してください。")
                sys.exit(1)

            step = 512 // divisions
            bands = [f"{8192 + i*step}_{8192 + (i+1)*step}" for i in range(divisions)]
            
            for band in bands:
                print(f"\n===== バンド {band} の処理を開始します =====")
                run_fringe_steps(
                    step_xml_files, 
                    processor=processor_type, 
                    use_freq_format=use_freq_flag,
                    add_quick_opt=add_quick_flag,
                    bandscythe_only=bandscythe_only_flag,
                    scan_half=args.scan_half,
                    scan_lag_ms=args.scan_lag_ms,
                    scan_lag_increasing_ms=args.scan_lag_increasing_ms,
                    scan_lag_decreasing_ms=args.scan_lag_decreasing_ms,
                    band=band,
                    scan_positions=scan_positions,
                    forward_direction=args.forward_direction,
                    scan_axis=args.scan_axis,
                    offset_scan_time=args.offset_scan_time,
                    on_length=args.on_length,
                    offset_step_time=args.offset_step_time,
                    rfi=args.rfi
                )
        else:
            run_fringe_steps(
                step_xml_files, 
                processor=processor_type, 
                use_freq_format=use_freq_flag,
                add_quick_opt=add_quick_flag,
                bandscythe_only=bandscythe_only_flag,
                scan_half=args.scan_half,
                scan_lag_ms=args.scan_lag_ms,
                scan_lag_increasing_ms=args.scan_lag_increasing_ms,
                scan_lag_decreasing_ms=args.scan_lag_decreasing_ms,
                scan_positions=scan_positions,
                forward_direction=args.forward_direction,
                scan_axis=args.scan_axis,
                offset_scan_time=args.offset_scan_time,
                on_length=args.on_length,
                offset_step_time=args.offset_step_time,
                rfi=args.rfi
            )

    print("--- 全ての処理が完了しました ---")

if __name__ == "__main__":
    try:
        main()
    except (ValueError, ET.ParseError, AttributeError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)




