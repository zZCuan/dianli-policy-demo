"""matplotlib 实现：把 ExecutionResult 里的数组画成若干 PNG。

绘图逻辑只依赖 execution_result 的通用结构（data/variables/results），
不针对任何具体公式；因此换一套公式也不必改这里。
"""
from pathlib import Path

import numpy as np

from config import OUTPUT_DIR
from .base import Visualizer

# 候选中文字体路径（按优先级）。ttc 集合字体的首个 face 也覆盖中日韩统一汉字，能渲染中文。
_CJK_FONT_CANDIDATES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansSC-Regular.ttf",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
]


class MatplotlibVisualizer(Visualizer):
    def __init__(self, output_dir=None):
        self.out = Path(output_dir or OUTPUT_DIR)
        self.out.mkdir(parents=True, exist_ok=True)
        self._cjk_family = None

    def _setup_cjk_font(self, plt):
        if self._cjk_family is not None:
            return
        import matplotlib.font_manager as fm
        for path in _CJK_FONT_CANDIDATES:
            if Path(path).exists():
                try:
                    fm.fontManager.addfont(path)
                    family = fm.FontProperties(fname=path).get_name()
                    plt.rcParams["font.family"] = [family, "DejaVu Sans"]
                    plt.rcParams["axes.unicode_minus"] = False
                    self._cjk_family = family
                    return
                except Exception:
                    continue
        # 找不到 CJK 字体时退化为默认字体（中文会显示为方块，但不报错）
        plt.rcParams["axes.unicode_minus"] = False
        self._cjk_family = ""

    def visualize(self, execution_result: dict) -> list:
        import matplotlib
        matplotlib.use("Agg")  # 无显示环境也能存图
        import matplotlib.pyplot as plt
        self._setup_cjk_font(plt)

        data = execution_result.get("data", {})
        variables = execution_result.get("variables", {})
        paths = []

        arrays = [
            (nm, v) for nm, v in data.items()
            if isinstance(v, np.ndarray) and v.ndim == 1
        ]
        if arrays:
            paths.append(self._overview(arrays, variables, plt))
            paths.append(self._compare_by_unit(arrays, variables, plt))

        out_arrays = [
            (nm, v) for nm, v in arrays
            if variables.get(nm, {}).get("role") == "output"
        ]
        if out_arrays:
            paths.append(self._outputs(out_arrays, variables, plt))

        # 失败公式提示
        failures = [r for r in execution_result.get("results", []) if not r.get("success")]
        if failures:
            paths.append(self._errors(failures, plt))
        return [p for p in paths if p]

    # ------------------------------------------------------------------
    def _meta(self, nm, variables):
        m = variables.get(nm, {})
        label = m.get("name") or nm
        unit = m.get("unit") or ""
        sym = m.get("symbol") or ""
        return label, unit, sym

    def _overview(self, arrays, variables, plt):
        n = len(arrays)
        cols = min(n, 3)
        rows = (n + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3 * rows), squeeze=False)
        for idx, (nm, v) in enumerate(arrays):
            ax = axes[idx // cols][idx % cols]
            ax.plot(np.arange(len(v)), v, marker=".", linewidth=1.3)
            label, unit, sym = self._meta(nm, variables)
            ax.set_title(f"{label}\n{sym}", fontsize=9)
            ax.set_xlabel("时段 t")
            ax.set_ylabel(unit)
            ax.grid(alpha=0.3)
        for idx in range(n, rows * cols):
            axes[idx // cols][idx % cols].axis("off")
        fig.suptitle("各变量时间序列总览")
        fig.tight_layout()
        p = self.out / "overview.png"
        fig.savefig(p, dpi=110)
        plt.close(fig)
        return str(p)

    def _compare_by_unit(self, arrays, variables, plt):
        # 按单位分组，同单位画在同一坐标系
        groups: dict[str, list] = {}
        for nm, v in arrays:
            _, unit, _ = self._meta(nm, variables)
            groups.setdefault(unit or "(无单位)", []).append((nm, v))
        multi = {u: lst for u, lst in groups.items() if len(lst) > 1}
        if not multi:
            return None
        keys = list(multi)
        cols = min(len(keys), 2)
        rows = (len(keys) + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(7 * cols, 3.4 * rows), squeeze=False)
        for idx, unit in enumerate(keys):
            ax = axes[idx // cols][idx % cols]
            for nm, v in multi[unit]:
                label, _, _ = self._meta(nm, variables)
                ax.plot(np.arange(len(v)), v, marker=".", linewidth=1.3, label=label)
            ax.set_title(f"同量纲对比 [{unit}]")
            ax.set_xlabel("时段 t")
            ax.set_ylabel(unit)
            ax.legend(fontsize=8)
            ax.grid(alpha=0.3)
        for idx in range(len(keys), rows * cols):
            axes[idx // cols][idx % cols].axis("off")
        fig.suptitle("同量纲变量对比")
        fig.tight_layout()
        p = self.out / "compare.png"
        fig.savefig(p, dpi=110)
        plt.close(fig)
        return str(p)

    def _outputs(self, out_arrays, variables, plt):
        n = len(out_arrays)
        fig, axes = plt.subplots(n, 1, figsize=(9, 3.4 * n), squeeze=False)
        for i, (nm, v) in enumerate(out_arrays):
            ax = axes[i][0]
            x = np.arange(len(v))
            ax.bar(x, v, width=0.7, color="#3a7ca5")
            label, unit, sym = self._meta(nm, variables)
            ax.set_title(f"{label} {sym}  ({unit})")
            ax.set_xlabel("时段 t")
            ax.set_ylabel(unit)
            ax.axhline(0, color="gray", linewidth=0.6)
            ax.grid(alpha=0.3, axis="y")
        fig.suptitle("公式输出结果")
        fig.tight_layout()
        p = self.out / "outputs.png"
        fig.savefig(p, dpi=110)
        plt.close(fig)
        return str(p)

    def _errors(self, failures, plt):
        fig, ax = plt.subplots(figsize=(8, 1.0 * len(failures) + 1))
        ax.axis("off")
        lines = ["执行失败的公式：", ""]
        for r in failures:
            lines.append(f"• {r['formula_id']}: {r.get('error')}")
        ax.text(0.01, 0.99, "\n".join(lines), va="top", ha="left",
                family="monospace", fontsize=9)
        p = self.out / "errors.png"
        fig.savefig(p, dpi=110, bbox_inches="tight")
        plt.close(fig)
        return str(p)
