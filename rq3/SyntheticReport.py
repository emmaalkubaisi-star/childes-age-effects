# SyntheticReport.py
"""The PDF of the synthetic children (pictures only): how often each norm agrees with each rule, and the level each rule
and each norm gives at every age and MLU."""
from __future__ import annotations

import datetime
import re
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from common.PdfReport import PdfReport
from common.PlotStyle import PlotStyle
from rq3.SyntheticChildren import SyntheticChildren

if TYPE_CHECKING:
    from rq3.SameNetwork import SameNetwork


class SyntheticReport(PdfReport):
    """Builds Results\\RQ3_test_ai_synth.pdf. It is a PdfReport (common\\PdfReport.py makes the pages); this class draws
    them.

    Pictures only; the tables and the notes are in the Excel file (SyntheticChildren.save_excel). Pages: 1. which
    norm agrees with which rule (bars; the blocks of sheet Summary); 2. one map per rule and per norm: the level of
    every synthetic child (age across, MLU up), with a small table of Brown's stages in the legend panel; 3. the
    same-network check (only when the two AIs chose different versions): each AI with its own version and with the
    other AI's version.
    """

    LABEL = "RQ3 synthetic children"
    # the five levels, from very low (red) to very high (blue), with a grey middle (PlotStyle.DIVERGING)
    LEVEL_COLOURS = ("#e34948", "#eba8a5", "#e2e1dc", "#a1c0e6", "#2a78d6")
    NO_LABEL = "#ffffff"
    RULE_COLOURS = ("#b06f1c", "#2f6fb8")  # the bars of brown-stages and miller-chapman-1981 (in LABELS order)

    def __init__(self, synthetic: SyntheticChildren, same: SameNetwork | None = None):
        """Set up the report; save() draws the pages and writes the PDF.

        Args:
            synthetic: The synthetic children, after run().
            same: The same-network check, after run_synthetic(), or None.
        """
        super().__init__()
        self.s = synthetic
        self.same = same
        self.run_date = datetime.date.today()

    def save(self, path: Path) -> None:
        """Write the PDF. The file is closed even if a page fails.

        Args:
            path: Where to save the PDF.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        self.open(path, self.LABEL)
        try:
            self.agreement_page()
            self.maps_page()
            if self.same and not self.same.same_version:
                self.same_page()
        finally:
            self.close()

    def agreement_page(self) -> None:
        """Which norm agrees with which rule, as bars: one panel per way of counting (the blocks of sheet Summary),
        one pair of bars per norm (and for the two rules compared with each other); the last panel of the grid is
        empty."""
        counts = [("level", "", "Same level (of 5)"), ("balanced", "", "Balanced share")]
        counts += [("by level", level, f"When the rule says {level}") for level in self.s.LEVELS]
        rows = list(self.s.norms) + [self.s.OTHER_RULE]
        fig, axes = PlotStyle.page("Which norm agrees with which rule", rows=2, cols=4,
                                   note="Each bar: how often the norm gives a synthetic child the same level as the "
                                        "rule (the bar's colour). 'the other rule': the two rules compared with each "
                                        "other. The numbers are in RQ3_test_ai_synth.xlsx, sheet Summary. "
                                        + self.s.tested_text())
        width = 0.38
        for ax, (count, level, title) in zip(axes.flat, counts):
            for j, label in enumerate(self.s.LABELS):
                for i, other in enumerate(rows):
                    if other == self.s.OTHER_RULE:
                        other = next(x for x in self.s.LABELS if x != label)
                    share, _ = self.s.summary_cell(label, other, count, level)
                    x = i + (j - 0.5) * width
                    if share is None:
                        ax.text(x, 2, "none", ha="center", va="bottom", fontsize=5.5, color=PlotStyle.INK2,
                                rotation=90)
                        continue
                    ax.bar(x, 100 * share, width * 0.92, color=self.RULE_COLOURS[j], zorder=3)
                    ax.text(x, 100 * share + 1.5, self.s.percent(share), ha="center", va="bottom", fontsize=5.5,
                            color=PlotStyle.INK)
            ax.set_title(title, fontsize=9)
            ax.set_ylim(0, 112)
            ax.set_yticks([0, 25, 50, 75, 100])
            ax.set_yticklabels(["0%", "", "50%", "", "100%"])
            ax.set_xticks(range(len(rows)))
            ax.set_xticklabels([self.short(r) for r in rows], fontsize=6)
            ax.grid(axis="x", visible=False)
        for ax in axes.flat[len(counts):]:                      # a grid panel with nothing to show
            ax.set_visible(False)
        handles = [Patch(facecolor=c, label=name + (f" ({self.s.tested_names()} only)" if name == self.s.BROWN
                                                    else ""))
                   for c, name in zip(self.RULE_COLOURS, self.s.LABELS)]
        fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.98, 0.955), ncol=2, fontsize=8,
                   title="The rule", title_fontsize=8)
        fig.subplots_adjust(hspace=0.55, bottom=0.14)
        self.add(fig)

    def same_page(self) -> None:
        """Page 3: the same-network check: how often each AI agrees with each rule with its own version of the
        network and with the other AI's version."""
        s = self.same.synthetic
        names = [name for name, _ in self.same.norms()]
        # under the bars: the AI, then its version ('A, its own' or 'with P')
        ticks = [self.short(norm.label, 16) + "\n" + (f"{norm.chosen[0]}, its own" if norm in (self.same.model,
                                                       self.same.kideval_model) else f"with {norm.chosen[0]}")
                 for _, norm in self.same.norms()]
        fig, axes = PlotStyle.page("Same network: agreement with the rules when the AIs swap versions", cols=2,
                                   note="Each bar: how often the norm gives a synthetic child the same level as the "
                                        "rule (the bar's colour). Each AI is shown with its own version of the network "
                                        "and made again with the other AI's version. Where an AI's two pairs of bars "
                                        "are about equally high, the version hardly changes its agreement with the "
                                        "rules. The numbers are in RQ3_test_ai_synth.xlsx, sheet Same network. "
                                        + s.tested_text())
        width = 0.38
        for ax, count, title in ((axes[0][0], "level", "Same level (of 5)"), (axes[0][1], "balanced",
                                                                            "Balanced share")):
            for j, label in enumerate(s.LABELS):
                for i, name in enumerate(names):
                    if count == "level":
                        a = s.agreement(label, name)
                        share = a["same level"] / a["rows"] if a["rows"] else None
                    else:
                        share = s.balanced(label, name)
                    if share is None:
                        continue
                    x = i + (j - 0.5) * width
                    ax.bar(x, 100 * share, width * 0.92, color=self.RULE_COLOURS[j], zorder=3)
                    ax.text(x, 100 * share + 1.5, s.percent(share), ha="center", va="bottom", fontsize=7,
                            color=PlotStyle.INK)
            ax.set_title(title, fontsize=10)
            ax.set_ylim(0, 112)
            ax.set_yticks([0, 25, 50, 75, 100])
            ax.set_yticklabels(["0%", "", "50%", "", "100%"])
            ax.set_xticks(range(len(names)))
            ax.set_xticklabels(ticks, fontsize=7)
            ax.grid(axis="x", visible=False)
        handles = [Patch(facecolor=c, label=name + (f" ({s.tested_names()} only)" if name == s.BROWN else ""))
                   for c, name in zip(self.RULE_COLOURS, s.LABELS)]
        fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.98, 0.955), ncol=2, fontsize=8,
                   title="The rule", title_fontsize=8)
        fig.subplots_adjust(top=0.82, bottom=0.2)
        self.add(fig)

    @staticmethod
    def short(name: str, width: int = 12) -> str:
        """A name on short lines, broken after a dash or a space, so the names under the bars do not run into each
        other.

        Args:
            name: e.g. 'kideval-engu-toyplay-ai'.
            width: The most characters on one line (a longer part keeps its own line).

        Returns:
            e.g. 'kideval-\\nengu-\\ntoyplay-ai'.
        """
        lines = [""]
        for part in re.findall(r"[^- ]+(?:-| |$)", name):
            if lines[-1] and len(lines[-1] + part) > width:
                lines.append("")
            lines[-1] += part
        return "\n".join(line.strip() for line in lines)

    def add(self, fig) -> None:
        """PdfReport.add() (the page number), plus the run date at the top right of the page.

        Args:
            fig: The page (a matplotlib figure).
        """
        fig.text(0.98, 0.975, f"{self.LABEL}, run on {self.run_date:%d %b %Y}", ha="right", va="top", fontsize=8,
                 color=PlotStyle.INK2)
        super().add(fig)

    def grid(self, name: str) -> np.ndarray:
        """The levels of one rule or norm as a grid of numbers: one row per MLU, one column per month.

        Args:
            name: The rule or norm.

        Returns:
            0 (very low) to 4 (very high), or -1 where the rule gives no label.
        """
        months, mlus = self.s.months, self.s.mlus()
        out = np.full((len(mlus), len(months)), -1)
        col = {m: i for i, m in enumerate(months)}
        row = {m: i for i, m in enumerate(mlus)}
        for r in self.s.rows:
            level = r["level"][name]
            if level is not None:
                out[row[r["mlu"]], col[int(r["age"])]] = self.s.LEVELS.index(level)
        return out

    def maps_page(self) -> None:
        """The level of every synthetic child by each rule and each norm (one map each)."""
        fig, axes = PlotStyle.page("The level of every synthetic child, by each rule and each norm", rows=2, cols=3,
                                   note="Each small square is one synthetic child: its age (across) and its MLU (up). "
                                        "Colour = its level. The first two maps are the rules that give the known "
                                        f"level ({self.s.BROWN}: the expected stage is typical, one stage away low or "
                                        "high, two or more very low or very high). The other three maps are the "
                                        "RQ3 norms. A norm that agrees with a rule has the same colours in the same "
                                        f"places. {self.s.BROWN} tests only the stages expected at these ages "
                                        f"({self.s.tested_names()}; written under the map).")
        fig.subplots_adjust(bottom=0.13)                 # room for the three lines of the note
        months, mlus = self.s.months, self.s.mlus()
        step = self.s.MLU_STEP
        x_edges = np.arange(months[0] - 0.5, months[-1] + 1.0)
        y_edges = np.array([mlus[0] - step / 2] + [m + step / 2 for m in mlus])
        colours = ListedColormap([self.NO_LABEL, *self.LEVEL_COLOURS])
        panels = list(axes.flat)
        for ax, name in zip(panels, self.s.names):
            ax.imshow(self.grid(name) + 1, cmap=colours, vmin=-0.5, vmax=len(self.LEVEL_COLOURS) + 0.5,
                      origin="lower", extent=(x_edges[0], x_edges[-1], y_edges[0], y_edges[-1]), aspect="auto",
                      interpolation="nearest")
            ax.set_title(f"{name}\n({self.s.tested_names()} only)" if name == self.s.BROWN else name, fontsize=9)
            ax.set_xlim(x_edges[0], x_edges[-1])
            ax.set_ylim(y_edges[0], y_edges[-1])
            ax.set_xticks([m for m in months if m % 3 == 0])
            ax.set_xlabel("Age (months)")
            ax.set_ylabel("MLU (morphemes)")
            ax.grid(False)
            if name == self.s.BROWN:                 # the expected stage under each group of months
                for stage, _, start, end in self.s.STAGES:
                    first, last = max(start, months[0]), min(end if end is not None else months[-1], months[-1])
                    if first <= last:
                        ax.axvline(last + 0.5, color=PlotStyle.INK2, lw=0.6, ls=":")
                        ax.text((first + last) / 2, y_edges[0] + 0.08, stage.replace(" ", "\n"), ha="center",
                                va="bottom", fontsize=7, color=PlotStyle.INK)
        legend = panels[len(self.s.names)] if len(self.s.names) < len(panels) else None
        for ax in panels[len(self.s.names):]:
            PlotStyle.hide(ax)
        if legend is not None:
            handles = [Patch(facecolor=c, edgecolor=PlotStyle.GRID, label=level)
                       for c, level in zip(self.LEVEL_COLOURS[::-1], self.s.LEVELS[::-1])]
            if any(r["level"][n] is None for r in self.s.rows for n in self.s.names):
                handles.append(Patch(facecolor=self.NO_LABEL, edgecolor=PlotStyle.MUTED, label="no label"))
            legend.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 1.0), borderaxespad=0.0,
                          title="Level", fontsize=8, title_fontsize=8.5, labelspacing=0.3, alignment="left")
            legend.text(0.5, 1.0, "very high: score above +2\nhigh: +1 to +2\ntypical: -1 to +1\nlow: -2 to -1\n"
                                  "very low: below -2\nscore = (MLU - mean) / SD", transform=legend.transAxes,
                        va="top", fontsize=8, color=PlotStyle.INK2, linespacing=1.5)
            self.stage_table(legend)
        self.add(fig)

    def stage_table(self, ax) -> None:
        """The brown-stages rule as a small table in the legend panel: each stage the rule tests at these ages
        (SyntheticChildren.tested_stages()) with its MLUs and the months where it is expected
        (SyntheticChildren.STAGES), under three lines on how the rule gives the level.

        Args:
            ax: The legend panel.
        """
        rows = []
        for i, _, _ in self.s.tested_stages():
            stage, _, start, end = self.s.STAGES[i]
            rows.append((stage, self.s.stage_mlu(i), f"{start}-{end}" if end is not None else f"{start} or more"))
        height = 0.05 * (len(rows) + 1)              # the table's height in the panel: one 0.05 per row
        ax.text(0.0, height + 0.06, f"{self.s.BROWN} (Miller & Chapman, 1981, Table 6):\nthe expected stage is "
                                    "typical; one stage away is low or high;\ntwo or more stages away is very low or "
                                    "very high",
                transform=ax.transAxes, va="bottom", fontsize=7.5, color=PlotStyle.INK2, linespacing=1.4)
        table = ax.table(cellText=rows, colLabels=("Stage", "MLU", "Expected at (months)"), cellLoc="center",
                         colWidths=(0.32, 0.28, 0.40), bbox=(0.0, 0.0, 1.0, height))
        table.auto_set_font_size(False)
        table.set_fontsize(7.5)
        for (row, _), cell in table.get_celld().items():
            cell.set_edgecolor(PlotStyle.GRID)
            cell.set_linewidth(0.6)
            cell.get_text().set_color(PlotStyle.INK if row == 0 else PlotStyle.INK2)
            if row == 0:
                cell.get_text().set_fontweight("bold")
