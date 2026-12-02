"""Generate a labeled multipage vector PDF from the native-grid slices."""
import errno
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


@dataclass
class SliceSection:
    title: str
    fixed_label: str
    unit: str
    fixed_values: Sequence[float]
    plot: Callable


def format_fixed_coordinate(value, unit):
    """Keep the sign and native coordinate precision visible in page headings."""
    precision = 3 if unit == "arcmin" else 2
    value = round(float(value), precision)
    if value == 0:
        value = 0.0
    return f"{value:+.{precision}f}".rstrip("0").rstrip(".") + f" {unit}"


def save_slice_report(path, sections, subtitle):
    """Write two adjacent cuts per A4 landscape page; each cut has two panels."""
    sections = [section for section in sections if len(section.fixed_values)]
    if not sections:
        return None
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    total_pages = sum(math.ceil(len(section.fixed_values) / 2) for section in sections)
    page = 0
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.stem + "_", suffix=".pdf", delete=False) as temp:
        temporary_path = Path(temp.name)
    try:
        with PdfPages(temporary_path, metadata={"Title": "Holography slice report", "Subject": subtitle}) as pdf:
            with plt.rc_context({"font.size": 10, "axes.labelsize": 11,
                                 "axes.titlesize": 12, "xtick.labelsize": 10, "ytick.labelsize": 10}):
                for section in sections:
                    for start in range(0, len(section.fixed_values), 2):
                        page += 1
                        fig, axes = plt.subplots(2, 2, figsize=(11.69, 8.27), sharex="col", sharey="row")
                        try:
                            for col in range(2):
                                index = start + col
                                if index >= len(section.fixed_values):
                                    for ax in axes[:, col]:
                                        ax.set_visible(False)
                                    continue
                                section.plot(axes[:, col], index)
                                fixed = format_fixed_coordinate(section.fixed_values[index], section.unit)
                                axes[0, col].set_title(f"{section.fixed_label} = {fixed}", fontweight="bold", pad=10)
                                # A labeled y-axis on every column makes detached pages easy to interpret.
                                for ax in axes[:, col]:
                                    ax.tick_params(labelleft=True)
                            fig.suptitle(section.title, fontsize=15, fontweight="bold", y=0.97)
                            fig.text(0.5, 0.925, subtitle, ha="center", fontsize=10)
                            end = min(start + 2, len(section.fixed_values))
                            cut_range = f"{start + 1}–{end}" if end > start + 1 else str(end)
                            fig.text(0.075, 0.035,
                                     f"{section.fixed_label} | {cut_range} / {len(section.fixed_values)} cuts",
                                     fontsize=9)
                            fig.text(0.94, 0.035, f"{page} / {total_pages}", ha="right", fontsize=10)
                            fig.subplots_adjust(left=0.085, right=0.96, top=0.865, bottom=0.12,
                                                hspace=0.16, wspace=0.34)
                            pdf.savefig(fig)
                        finally:
                            plt.close(fig)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise
    try:
        os.replace(temporary_path, path)
    except OSError as exc:
        if exc.errno not in (errno.EACCES, errno.EPERM, errno.EBUSY, errno.EINVAL):
            raise
        print(f"[WARN] PDFの置換に失敗しました: {path} ({exc})")
        return temporary_path
    return path
