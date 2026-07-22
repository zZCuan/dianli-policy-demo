"""Streamlit front end for the electricity policy formula demo."""
from __future__ import annotations

import hashlib
import io
import itertools
import json
import re
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from lxml import etree

import config
from input_data import InputProvider
from llm.openai_compat import OpenAICompatClient
from pipeline.code_generator import CodeGenerator
from pipeline.executor import Executor
from pipeline.extractor import Extractor
from pipeline.processor import Processor

st.set_page_config(page_title="电力交易政策规则自动解析与计算仿真系统", page_icon="⚡", layout="wide")
st.markdown("""
<style>
:root{--sg:#008c74;--sg-deep:#005b4d;--sg-dark:#073b35;--mint:#eaf6f2;--gold:#c9a75d;--ink:#172b28;--muted:#667b77;--line:#dbe8e4}
.stApp{background:linear-gradient(180deg,#f7faf9 0,#f3f8f6 52%,#f8faf9 100%)}
html,body,[class*=css]{font-family:"Microsoft YaHei","PingFang SC","Noto Sans CJK SC",Arial,sans-serif;color:var(--ink)}
.block-container{max-width:1500px;padding-top:4.25rem;padding-bottom:3rem}
[data-testid=stSidebar]{background:linear-gradient(180deg,#063d36 0%,#075247 58%,#04352f 100%);border-right:1px solid rgba(255,255,255,.1)}
[data-testid=stSidebar] *{color:#f1fbf8!important}
[data-testid=stSidebar] hr{border-color:rgba(255,255,255,.14)}
[data-testid=stSidebar] [data-testid=stAlert]{background:rgba(255,255,255,.10);border:1px solid rgba(255,255,255,.14)}
.masthead{display:flex;align-items:center;justify-content:space-between;min-height:64px;padding:8px 3px 18px;border-bottom:1px solid var(--line);margin-bottom:18px}
.brand{display:flex;align-items:center;gap:12px;min-height:48px}.brand-mark{display:grid;place-items:center;flex:0 0 44px;width:44px;height:44px;line-height:1;overflow:visible;border-radius:12px;background:linear-gradient(145deg,#00a987,#007963);color:white;font-size:23px;font-weight:800;box-shadow:0 8px 20px rgba(0,140,116,.22)}
.brand-cn{font-size:19px;font-weight:800;letter-spacing:1px;color:#123b35;white-space:nowrap}.brand-en{font-size:10px;letter-spacing:1.4px;color:#6d827e;margin-top:3px}.project-name{font-size:17px;font-weight:700;color:#264943}.project-tag{display:inline-block;margin-left:10px;padding:4px 9px;border-radius:6px;background:#e8f4f0;color:#08745f;font-size:11px;font-weight:700;border:1px solid #cde6de}
.hero{position:relative;overflow:hidden;padding:38px 40px;border-radius:20px;color:white;margin:0 0 20px;background:radial-gradient(circle at 87% 12%,rgba(94,211,174,.24),transparent 30%),linear-gradient(118deg,#063a34 0%,#006b59 56%,#008c74 100%);box-shadow:0 16px 42px rgba(4,70,59,.18)}
.hero:after{content:"";position:absolute;width:310px;height:310px;border:1px solid rgba(255,255,255,.1);border-radius:50%;right:-100px;top:-170px;box-shadow:0 0 0 44px rgba(255,255,255,.025),0 0 0 88px rgba(255,255,255,.018)}
.hero h1{margin:0 0 12px;font-size:35px;line-height:1.25;letter-spacing:.5px;color:white}.hero p{margin:0;color:#d9eee8;font-size:16px;max-width:850px;line-height:1.8}.eyebrow{letter-spacing:2.4px;font-size:11px;color:#93dfc9;font-weight:700;margin-bottom:10px}.flow{display:flex;gap:8px;flex-wrap:wrap;margin-top:23px}.flow span{padding:7px 12px;border-radius:7px;border:1px solid rgba(255,255,255,.16);background:rgba(255,255,255,.08);font-size:12px;color:#e7f7f2}
.value-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:0 0 22px}.value-item{padding:16px 18px;background:white;border:1px solid var(--line);border-radius:13px;box-shadow:0 5px 18px rgba(19,77,67,.055)}.value-item small{display:block;color:#71847f;font-size:11px;margin-bottom:6px}.value-item strong{color:#174a41;font-size:15px}.value-dot{display:inline-block;width:7px;height:7px;border-radius:50%;background:#00a37e;margin-right:7px;box-shadow:0 0 0 4px #e4f5ef}
.section{display:flex;align-items:center;gap:11px;font-size:21px;font-weight:750;margin:23px 0 15px;color:#173d36}.step{display:inline-grid;place-items:center;min-width:32px;height:32px;padding:0 7px;border-radius:8px;color:white;background:linear-gradient(135deg,#009d80,#04715f);font-size:12px;box-shadow:0 6px 14px rgba(0,140,116,.18)}
.card{padding:19px 21px;border:1px solid var(--line);border-radius:14px;background:rgba(255,255,255,.96);box-shadow:0 7px 24px rgba(19,77,67,.06)}
.formula{padding:20px;color:white;border-radius:14px;background:linear-gradient(135deg,#073e37,#08705f);min-height:110px;border-left:4px solid #d3b56d}.formula small{color:#aee7d5;letter-spacing:1.3px}.formula div{font-family:Consolas,monospace;font-size:23px;margin-top:18px;overflow-wrap:anywhere}
.metric{padding:15px 17px;border-radius:13px;background:white;border:1px solid var(--line);box-shadow:0 5px 16px rgba(15,79,66,.045)}.metric small{color:#73847f;display:block;margin-bottom:5px}.metric strong{font-size:22px;color:#075f50;overflow-wrap:anywhere}
.stButton>button{border:0;border-radius:9px;font-weight:700;min-height:44px;color:white;background:linear-gradient(100deg,#009b7d,#007461);box-shadow:0 7px 18px rgba(0,140,116,.20)}.stButton>button:hover{filter:brightness(1.04);color:white;border:0;transform:translateY(-1px)}
[data-testid=stFileUploaderDropzone]{border:1.5px dashed #60aa99;border-radius:13px;background:#f6fbf9}
[data-testid=stDataFrame]{border-radius:12px;overflow:hidden;border:1px solid var(--line)}
[data-baseweb=tab-list]{gap:4px;border-bottom:1px solid var(--line)}button[data-baseweb=tab]{padding:11px 16px;color:#526b66;font-weight:650}button[data-baseweb=tab][aria-selected=true]{color:#007863!important;border-bottom-color:#008c74!important}
[data-baseweb=select]>div,[data-testid=stNumberInputContainer],textarea{border-color:#d7e6e1!important;border-radius:9px!important;background:#fbfdfc!important}
[data-testid=stExpander]{background:rgba(255,255,255,.7);border:1px solid var(--line);border-radius:12px!important}
[data-testid=stAlert]{border-radius:10px;border:1px solid #d7e9e3}
.executive-note{margin-top:26px;padding:13px 16px;border-radius:10px;background:#f1f6f4;border-left:3px solid #008c74;color:#61736f;font-size:12px}
@media(max-width:900px){.masthead{align-items:flex-start;gap:14px}.project-name{display:none}.hero{padding:28px 22px}.hero h1{font-size:27px}.value-grid{grid-template-columns:repeat(2,1fr)}}
#MainMenu,footer{visibility:hidden}
</style>""", unsafe_allow_html=True)


W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"


def _mathml_transformer():
    xsl_path = Path(__file__).with_name("omml2mml.xsl")
    if not xsl_path.exists():
        raise FileNotFoundError("缺少 Word 公式转换文件 omml2mml.xsl")
    return etree.XSLT(etree.parse(str(xsl_path)))


def _paragraph_content(paragraph, transformer, formulas: list[str]) -> tuple[str, str]:
    """Return LLM text and human preview while preserving inline OMML equations."""
    llm_parts: list[str] = []
    preview_parts: list[str] = []

    def walk(node):
        tag = etree.QName(node).localname
        namespace = etree.QName(node).namespace
        if namespace == M_NS and tag in {"oMath", "oMathPara"}:
            # oMathPara contains oMath children; transform the outer object once.
            transformed = transformer(node)
            mathml = etree.tostring(transformed.getroot(), encoding="unicode")
            formulas.append(mathml)
            marker = f"[Word公式{len(formulas)}]"
            preview_parts.append(marker)
            llm_parts.append(f"{marker}<mathml>{mathml}</mathml>")
            return
        if namespace == W_NS and tag == "t":
            value = node.text or ""
            preview_parts.append(value)
            llm_parts.append(value)
            return
        if namespace == W_NS and tag in {"tab", "br", "cr"}:
            value = "\t" if tag == "tab" else "\n"
            preview_parts.append(value)
            llm_parts.append(value)
            return
        for child in node:
            walk(child)

    walk(paragraph)
    return "".join(llm_parts).strip(), "".join(preview_parts).strip()


def read_docx(raw: bytes) -> tuple[str, str, list[str]]:
    """Extract ordinary text and native Word OMML equations in document order."""
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        xml = archive.read("word/document.xml")
    root = etree.fromstring(xml)
    transformer = _mathml_transformer()
    formulas: list[str] = []
    llm_blocks: list[str] = []
    preview_blocks: list[str] = []
    for paragraph in root.xpath("//w:body//w:p", namespaces={"w": W_NS}):
        llm_text, preview_text = _paragraph_content(paragraph, transformer, formulas)
        if llm_text:
            llm_blocks.append(llm_text)
            preview_blocks.append(preview_text)
    return "\n".join(llm_blocks), "\n".join(preview_blocks), formulas


def formula_label(extraction: dict | None) -> str:
    fs = (extraction or {}).get("formulas", [])
    return "  ·  ".join(str(f.get("latex") or f.get("name") or f.get("id")) for f in fs) or "未识别到公式"


def formula_entries(extraction: dict | None) -> list[dict[str, str]]:
    """Return compact, display-safe formula metadata for version comparison."""
    entries = []
    for index, formula in enumerate((extraction or {}).get("formulas", []), start=1):
        entries.append({
            "id": str(formula.get("id") or f"formula_{index}"),
            "name": str(formula.get("name") or formula.get("id") or f"计算公式 {index}"),
            "latex": _clean_latex(formula.get("latex", "")),
        })
    return entries


def render_policy_formula_panel(title: str, filename: str, formulas: list[dict], key: str, fallback: str = "") -> None:
    """Render one selected formula as mathematics instead of raw LaTeX source."""
    with st.container(border=True):
        st.markdown(f"### {title}")
        st.caption(filename or "未命名政策文件")
        if formulas:
            selected = st.selectbox(
                "选择查看的公式",
                range(len(formulas)),
                format_func=lambda i: f"{i + 1:02d} · {formulas[i].get('name') or formulas[i].get('id')}",
                key=key,
                label_visibility="collapsed",
            )
            item = formulas[selected]
            st.markdown(f"**{item.get('name') or item.get('id')}**")
            if item.get("latex"):
                st.latex(_clean_latex(item["latex"]))
            else:
                st.info("该规则没有可渲染的数学公式。")
        elif fallback and fallback != "未识别到公式":
            parts = [part.strip() for part in fallback.split("·") if part.strip()]
            selected = st.selectbox(
                "选择查看的公式",
                range(len(parts)),
                format_func=lambda i: f"{i + 1:02d} · 计算公式",
                key=f"{key}_legacy",
                label_visibility="collapsed",
            )
            st.latex(_clean_latex(parts[selected]))
        else:
            st.info("未识别到可展示的公式。")


def _clean_latex(value: str) -> str:
    return str(value or "").strip().strip("$")


def _symbol_key(value: str) -> str:
    return "".join(str(value or "").split())


def stable_variable_identity(variable: dict) -> str:
    """Return a stable semantic key independent of model output order and formatting."""
    value = str(variable.get("symbol") or variable.get("name") or variable.get("python_name") or "")
    value = _clean_latex(value)
    value = re.sub(r"\\(?:text|mathrm|operatorname)\s*\{([^{}]*)\}", r"\1", value)
    value = value.replace(r"\left", "").replace(r"\right", "")
    normalized = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff]+", "", value).lower()
    return normalized or str(variable.get("python_name") or "variable").lower()


def stable_variable_sort_key(variable: dict) -> tuple[str, str]:
    return stable_variable_identity(variable), str(variable.get("python_name") or "")


def variable_search_text(variable: dict) -> str:
    return " ".join(
        str(variable.get(key, "") or "").lower()
        for key in ("python_name", "symbol", "name", "description")
    )


def is_deviation_period_set(variable: dict) -> bool:
    text = variable_search_text(variable)
    identity = stable_variable_identity(variable)
    return (
        any(keyword in text for keyword in ("执行偏差时段集合", "执行偏差时段集", "偏差时段集合", "deviation period"))
        or (identity.startswith("d") and any(keyword in text for keyword in ("执行偏差", "deviation")))
    )


def is_allowed_deviation_rate(variable: dict) -> bool:
    text = variable_search_text(variable)
    identity = stable_variable_identity(variable)
    return (
        any(keyword in text for keyword in ("允许偏差率", "允许偏差", "allowed deviation", "tolerance"))
        or identity in {"m2", "m_2"}
    )


def power_series_role(variable: dict) -> str | None:
    """Classify the two source series used to derive execution-deviation periods."""
    text = variable_search_text(variable)
    identity = stable_variable_identity(variable)
    is_power = any(keyword in text for keyword in ("功率", "power")) or identity.startswith("p")
    if not is_power:
        return None
    if any(keyword in text for keyword in ("指令功率", "下达的出力指令", "中标出力", "出清出力", "计划出力", "计划功率", "dispatch", "instruction", "zhiling", "zhongbiao")):
        return "instruction"
    if any(keyword in text for keyword in ("实际功率", "实测功率", "实际发电", "实际出力", "实时发电功率", "实际发（放）电或用（充）电功率", "actual", "shiji")):
        return "actual"
    return None


def as_period_array(value: Any, periods: int) -> np.ndarray | None:
    if callable(value):
        return None
    array = np.asarray(value, dtype=float)
    if array.ndim == 0 or array.size == 1:
        return np.full(periods, float(array.reshape(-1)[0]), dtype=float)
    if array.size == periods:
        return array.reshape(-1).astype(float)
    return None


def stable_series_randomness(random_seed: int, variable: dict) -> tuple[float, np.random.Generator]:
    """Bind phase and random draws to the variable itself, not its card position."""
    identity = stable_variable_identity(variable)
    digest = hashlib.sha256(f"{int(random_seed)}|{identity}".encode("utf-8")).digest()
    variable_seed = int.from_bytes(digest[:8], "big", signed=False)
    phase_fraction = int.from_bytes(digest[8:16], "big", signed=False) / float(2**64)
    return 2 * np.pi * phase_fraction, np.random.default_rng(variable_seed)


@st.cache_data(show_spinner=False)
def parse_policy_cached(text: str, fingerprint: str, model_name: str, cache_version: str = "policy-parser-v4-index-set-fix") -> tuple[dict, dict]:
    """Reuse identical extraction and code-generation results across browser sessions."""
    del fingerprint, model_name, cache_version
    llm = OpenAICompatClient()
    extraction = Extractor(llm).extract(text)
    processed = Processor().process(extraction)
    code = CodeGenerator(llm).generate(processed)
    return extraction, code


def code_symbol_mapping(code: dict | None) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for formula in (code or {}).get("formulas", []):
        for item in formula.get("input_params", []) + formula.get("output_params", []):
            symbol = item.get("symbol", "")
            if symbol and item.get("python_name"):
                mapping.setdefault(_symbol_key(symbol), item["python_name"])
    return mapping


def render_variable_table(rows: list[dict], python_names: dict[str, str]) -> None:
    with st.container(height=350, border=True):
        head = st.columns([1.25, 1.1, 1.25, 2.4])
        for column, title in zip(head, ["政策符号", "执行变量", "名称", "含义"]):
            column.markdown(f"**{title}**")
        st.divider()
        for row in rows:
            columns = st.columns([1.25, 1.1, 1.25, 2.4])
            symbol = _clean_latex(row.get("符号", ""))
            columns[0].markdown(f"${symbol}$" if symbol else "—")
            columns[1].code(python_names.get(_symbol_key(row.get("符号", "")), "—"), language=None)
            columns[2].markdown(row.get("名称") or "—")
            columns[3].markdown(row.get("含义") or "—")
            st.markdown('<hr style="margin:.3rem 0;border:none;border-top:1px solid #edf1f7">', unsafe_allow_html=True)


def render_code_mapping(formula: dict) -> None:
    rows = []
    for direction, key in [("输入", "input_params"), ("输出", "output_params")]:
        for item in formula.get(key, []):
            rows.append({
                "方向": direction,
                "政策符号": item.get("symbol", ""),
                "执行变量": item.get("python_name", ""),
                "含义": item.get("name", ""),
            })
    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def variables(code: dict) -> tuple[list[dict], list[dict]]:
    ins, outs = {}, {}
    for f in code.get("formulas", []):
        for v in f.get("input_params", []): ins.setdefault(v["python_name"], v)
        for v in f.get("output_params", []): outs[v["python_name"]] = v
    return [v for k, v in ins.items() if k not in outs], list(outs.values())


def values(low: float, high: float, step: float) -> list[float]:
    if step <= 0 or high < low: return []
    n = int(np.floor((high-low)/step + 1e-9)) + 1
    result = [round(low+i*step, 12) for i in range(n)]
    if result and result[-1] < high-step*1e-6: result.append(high)
    return result


def formula_subset(code: dict, target_id: str) -> dict:
    """Return the target formula and all formulas it depends on."""
    by_id = {f.get("id"): f for f in code.get("formulas", [])}
    required: set[str] = set()

    def visit(formula_id: str) -> None:
        if formula_id in required or formula_id not in by_id:
            return
        required.add(formula_id)
        for dependency in by_id[formula_id].get("dependencies", []):
            visit(dependency)

    visit(target_id)
    return {"formulas": [f for f in code.get("formulas", []) if f.get("id") in required]}


def scalar_result(item: Any) -> Any:
    if isinstance(item, np.generic):
        return item.item()
    if isinstance(item, np.ndarray) and item.size == 1:
        return item.reshape(-1)[0].item()
    return item


def run_sweep(
    code: dict,
    leaves: list[dict],
    scan_name: str,
    scan_values: list[float],
    fixed: dict[str, Any],
    random_config: dict | None = None,
) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng((random_config or {}).get("seed", 2026))
    scenario_count = int((random_config or {}).get("scenarios", 1))
    for scan_value in scan_values:
        for scenario in range(scenario_count):
            current = dict(fixed)
            current[scan_name] = scan_value
            if random_config:
                for random_variable in random_config["variables"]:
                    random_name = random_variable["python_name"]
                    base_value = float(fixed[random_name])
                    standard_deviation = abs(base_value) * float(random_variable["std_percent"]) / 100.0
                    current[random_name] = float(rng.normal(base_value, standard_deviation))
            supplied = {}
            for variable in leaves:
                value = current[variable["python_name"]]
                # Generated time-indexed formulas are vectorized. A one-point sweep is
                # represented as a length-one series so t/t-1 code remains executable.
                if variable.get("kind") == "array" and np.isscalar(value):
                    value = [value]
                supplied[variable.get("symbol") or variable["python_name"]] = value
            result = Executor(InputProvider(supplied)).execute(code)
            row: dict[str, Any] = {scan_name: scan_value}
            if random_config:
                row["随机场景"] = scenario + 1
                for random_variable in random_config["variables"]:
                    random_name = random_variable["python_name"]
                    row[f"随机值_{random_name}"] = current[random_name]
            for name, item in current.items():
                if name != scan_name and not callable(item):
                    row[name] = item
            failures = [r for r in result.get("results", []) if not r.get("success")]
            row["运行状态"] = "失败" if failures else "成功"
            if failures: row["错误信息"] = "; ".join(str(r.get("error", "")) for r in failures)
            for key, item in result.get("data", {}).items():
                if key not in row and not callable(item):
                    item = scalar_result(item)
                    if np.isscalar(item): row[key] = item
            rows.append(row)
    return pd.DataFrame(rows)


def suggested_value(variable: dict) -> float:
    """Provide presentation-friendly defaults from variable semantics."""
    blob = f"{variable.get('symbol', '')} {variable.get('name', '')}".lower()
    if "lmp" in blob or "电价" in blob:
        return 350.0
    if "厂用电率" in blob or variable.get("python_name") == "d_i":
        return 0.05
    if "成本" in blob:
        return 220.0
    if "电量" in blob or "q_" in blob:
        return 75.0
    if "功率" in blob or "出力" in blob or "p_" in blob:
        return 300.0
    if str(variable.get("symbol", "")).startswith("M"):
        return 1.0
    return 1.0


def make_time_series(base: float, mode: str, amplitude_percent: float, noise_percent: float, periods: int, phase: float, rng) -> np.ndarray:
    index = np.arange(periods, dtype=float)
    series = np.full(periods, float(base), dtype=float)
    if mode in {"周期变化", "周期 + 随机"}:
        series += abs(base) * amplitude_percent / 100.0 * np.sin(2 * np.pi * index / periods + phase)
    if mode in {"随机波动", "周期 + 随机"}:
        series += rng.normal(0.0, abs(base) * noise_percent / 100.0, periods)
    if base >= 0:
        series = np.maximum(series, 0.0)
    return series


DEVIATION_MODE_SCENARIOS = [
    ("renewable", "新能源", 300.0, 12.0, 2.0, 6.0),
    ("coal", "燃煤机组", 450.0, 8.0, 1.5, 4.5),
    ("storage_discharge", "独立储能放电", 160.0, 15.0, 2.0, 7.0),
    ("storage_charge", "独立储能充电", 140.0, 15.0, 2.0, 7.0),
    ("vpp_generation", "虚拟电厂发电模式", 220.0, 14.0, 2.5, 6.5),
    ("vpp_load", "虚拟电厂用电模式", 200.0, 14.0, 2.5, 6.5),
]


def aggregate_display_for_scalar_output(
    code: dict,
    execution_data: dict[str, Any],
    target_formula_id: str,
    target_output_name: str,
    periods: int,
    deviation_masks_by_group: dict[str, np.ndarray] | None = None,
) -> dict[str, Any] | None:
    """Find the per-period contribution series behind a scalar aggregate output."""
    target_formula = next(
        (item for item in code.get("formulas", []) if item.get("id") == target_formula_id),
        None,
    )
    if not target_formula or target_output_name not in execution_data:
        return None
    target_value = np.asarray(execution_data[target_output_name])
    if target_value.ndim > 0 and target_value.size > 1:
        return None

    # 原政策最后一式保留主体下标 i，只对时段 t 求和。因此这里展示各类
    # 四类主体的六种计算模式各自汇总时段总额，不再擅自生成跨主体的“市场总额”。
    if target_formula_id == "total_execution_deviation_profit":
        group_labels = {
            "renewable": "新能源",
            "coal": "燃煤机组",
            "storage_discharge": "独立储能放电",
            "storage_charge": "独立储能充电",
            "vpp_generation": "虚拟电厂发电模式",
            "vpp_load": "虚拟电厂用电模式",
        }
        mode_masks = deviation_masks_by_group or {}
        period_mask = np.ones(periods, dtype=bool)
        selector_found = bool(mode_masks)
        selector_warning = ""
        for param in ([] if mode_masks else target_formula.get("input_params", [])):
            python_name = param.get("python_name", "")
            text = " ".join(str(param.get(key, "") or "") for key in ("name", "description", "symbol"))
            if python_name not in execution_data or not any(keyword in text for keyword in ("时段集合", "时段集", "偏差时段")):
                continue
            selector = np.asarray(execution_data[python_name])
            if selector.size != periods:
                continue
            selector_found = True
            selector = selector.reshape(-1)
            if selector.dtype == np.bool_:
                period_mask = selector
            else:
                numeric_selector = selector.astype(float)
                period_mask = np.isfinite(numeric_selector) & (numeric_selector != 0)
                unique_values = np.unique(numeric_selector[np.isfinite(numeric_selector)])
                if not np.all(np.isin(unique_values, [0.0, 1.0])):
                    selector_warning = "执行偏差时段集合 D 当前是连续数值序列；系统暂按“非零=有效时段”处理。请改用布尔值或 0/1 序列。"
            break
        if not selector_found:
            selector_warning = "未识别到执行偏差时段集合 D，当前按全部时段汇总；结果需结合允许偏差率 M2 复核。"
        grouped: dict[str, tuple[str, np.ndarray]] = {}
        for formula in code.get("formulas", []):
            if formula.get("id") == target_formula_id:
                continue
            for output in formula.get("output_params", []):
                python_name = output.get("python_name", "")
                if python_name not in execution_data:
                    continue
                value = execution_data[python_name]
                if callable(value):
                    continue
                array = np.asarray(value)
                if array.size != periods:
                    continue
                text = " ".join(
                    str(item or "").lower()
                    for item in (
                        formula.get("id"),
                        output.get("python_name"),
                        output.get("name"),
                        output.get("symbol"),
                    )
                )
                if not any(keyword in text for keyword in ("偏差", "获利", "profit", "piancha")):
                    continue
                group = None
                if "新能源" in text or "renewable" in text:
                    group = "renewable"
                elif "燃煤" in text or "coal" in text:
                    group = "coal"
                elif ("独立储能" in text or "storage" in text) and ("放电" in text or "discharge" in text):
                    group = "storage_discharge"
                elif ("独立储能" in text or "storage" in text) and ("充电" in text or "charge" in text):
                    group = "storage_charge"
                elif (
                    ("虚拟电厂" in text or "vpp" in text)
                    and any(keyword in text for keyword in ("放电", "发电", "discharge", "generation", "generator"))
                    and not any(keyword in text for keyword in ("用电", "负荷", "load", "charge"))
                ):
                    group = "vpp_generation"
                elif (
                    ("虚拟电厂" in text or "vpp" in text)
                    and any(keyword in text for keyword in ("用电", "负荷", "load"))
                ):
                    group = "vpp_load"
                if group and group not in grouped:
                    grouped[group] = (python_name, array.reshape(-1).astype(float))

        if grouped:
            included = [group_labels[key] for key in group_labels if key in grouped]
            missing = [group_labels[key] for key in group_labels if key not in grouped]
            component_columns = {
                group_labels[key]: grouped[key][0]
                for key in group_labels
                if key in grouped
            }
            component_totals = {}
            component_period_counts = {}
            for key in group_labels:
                if key not in grouped:
                    continue
                group_mask = np.asarray(mode_masks.get(key, period_mask), dtype=bool).reshape(-1)
                if group_mask.size != periods:
                    group_mask = period_mask
                component_totals[group_labels[key]] = float(np.sum(grouped[key][1][group_mask]))
                component_period_counts[group_labels[key]] = int(group_mask.sum())
            return {
                "mode": "subject_totals",
                "series_name": None,
                "series_label": "各主体执行偏差获利总额",
                "total": None,
                "included_components": included,
                "missing_components": missing,
                "component_columns": component_columns,
                "component_totals": component_totals,
                "component_period_counts": component_period_counts,
                "selected_period_count": int(sum(component_period_counts.values())),
                "selector_warning": selector_warning,
            }

    def base_name(name: str) -> str:
        normalized = str(name or "").lower()
        for suffix in ("_it", "_t", "_i"):
            if normalized.endswith(suffix):
                normalized = normalized[: -len(suffix)]
                break
        return normalized

    target_base = base_name(target_output_name)
    candidates: list[tuple[int, dict, np.ndarray]] = []
    selectors: list[np.ndarray] = []
    for param in target_formula.get("input_params", []):
        python_name = param.get("python_name", "")
        if python_name not in execution_data:
            continue
        value = execution_data[python_name]
        if callable(value):
            continue
        array = np.asarray(value)
        if array.size != periods:
            continue
        text = " ".join(str(param.get(key, "") or "") for key in ("name", "description", "symbol"))
        if any(keyword in text for keyword in ("时段集合", "时段集", "索引集合", "偏差时段")):
            selectors.append(array.reshape(-1))
            continue
        score = 0
        candidate_base = base_name(python_name)
        if candidate_base == target_base:
            score += 100
        elif candidate_base in target_base or target_base in candidate_base:
            score += 50
        if param.get("kind") == "array":
            score += 10
        candidates.append((score, param, array.reshape(-1).astype(float)))

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    if candidates[0][0] <= 10 and len(candidates) > 1:
        return None
    contributions = candidates[0][2]
    if selectors:
        selector = np.asarray(selectors[0])
        if selector.dtype == np.bool_:
            mask = selector
        else:
            mask = np.isfinite(selector.astype(float)) & (selector.astype(float) != 0)
        contributions = np.where(mask, contributions, 0.0)

    final_target = float(scalar_result(target_value))
    selected_param = candidates[0][1]
    return {
        "mode": "aggregate",
        "series_name": selected_param.get("python_name"),
        "series_label": selected_param.get("name") or selected_param.get("python_name"),
        "series": contributions,
        "total": final_target,
        "included_components": [],
        "missing_components": [],
        "component_columns": {},
        "component_totals": {},
        "selected_period_count": None,
        "selector_warning": "",
    }


def run_time_simulation(
    code: dict,
    leaves: list[dict],
    supplied_by_python: dict[str, Any],
    start_time,
    periods: int,
    interval_minutes: int,
    target_formula_id: str,
    target_output_name: str,
    deviation_masks_by_group: dict[str, np.ndarray] | None = None,
) -> tuple[pd.DataFrame, list[str], dict[str, Any]]:
    supplied = {
        variable.get("symbol") or variable["python_name"]: supplied_by_python[variable["python_name"]]
        for variable in leaves
    }
    execution = Executor(InputProvider(supplied)).execute(code)
    failures = [f"{item.get('formula_id')}: {item.get('error')}" for item in execution.get("results", []) if not item.get("success")]
    frame = pd.DataFrame({"时间": pd.date_range(start=start_time, periods=periods, freq=f"{interval_minutes}min")})
    for name, item in execution.get("data", {}).items():
        if callable(item):
            continue
        array = np.asarray(item)
        if array.ndim == 0 or array.size == 1:
            frame[name] = scalar_result(array)
        elif array.size == periods:
            frame[name] = array.reshape(-1)
    display_info: dict[str, Any] = {
        "mode": "time_series",
        "series_name": target_output_name,
        "series_label": target_output_name,
    }
    aggregate_info = aggregate_display_for_scalar_output(
        code,
        execution.get("data", {}),
        target_formula_id,
        target_output_name,
        periods,
        deviation_masks_by_group,
    )
    if aggregate_info is not None:
        if aggregate_info.get("mode") == "subject_totals":
            # 未选择具体主体 i 时，通用 R_i 没有唯一数值；避免把模型生成的
            # 占位标量复制到 96 个时点造成误导。
            frame = frame.drop(columns=[target_output_name], errors="ignore")
        else:
            frame[aggregate_info["series_name"]] = aggregate_info["series"]
            frame[target_output_name] = aggregate_info["total"]
        display_info = aggregate_info
    return frame, failures, display_info


def style_chart(fig):
    """Apply the restrained State Grid presentation theme to Plotly figures."""
    fig.update_layout(
        font=dict(family="Microsoft YaHei, Arial", color="#38524d", size=12),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        title_font=dict(color="#173d36", size=18),
        legend=dict(bgcolor="rgba(255,255,255,.86)", bordercolor="#dbe8e4", borderwidth=1),
    )
    fig.update_xaxes(gridcolor="#e8efed", linecolor="#cbdad6", zerolinecolor="#cbdad6")
    fig.update_yaxes(gridcolor="#e8efed", linecolor="#cbdad6", zerolinecolor="#cbdad6")
    return fig


for key, default in {"text":"","preview":"","word_formulas":[],"file":"","fingerprint":"","extraction":None,"code":None,"result":None,"simulation_meta":{},"time_result":None,"time_meta":{},"baseline":None}.items():
    st.session_state.setdefault(key, default)

with st.sidebar:
    st.markdown("## 黑龙江电力交易规则仿真")
    st.caption("Policy Intelligence & Simulation")
    st.divider()
    st.markdown("#### 任务进度")
    for label, done in [
        ("上传政策文件", st.session_state.text),
        ("文件解析识别", st.session_state.extraction and st.session_state.code),
        ("政策规则仿真", isinstance(st.session_state.time_result, pd.DataFrame)),
        ("政策版本对比", bool(st.session_state.baseline) and isinstance(st.session_state.time_result, pd.DataFrame)),
    ]:
        st.markdown(f"{'●' if done else '○'} &nbsp; {label}")
    st.divider()
    st.markdown("#### 智能引擎")
    st.markdown("**政策规则解析模型**")
    st.caption("结构化规则解析")
    if config.is_llm_configured():
        st.success("模型服务正常")
    else:
        st.error("模型服务未配置")
    st.divider()
    if st.button("重置当前演示",use_container_width=True):
        for k in list(st.session_state): del st.session_state[k]
        st.rerun()

formula_count = len((st.session_state.extraction or {}).get("formulas", []))
service_status = "运行正常" if config.is_llm_configured() else "待配置"
st.markdown(
    f"""
<div class="masthead">
  <div class="brand"><div class="brand-mark">电</div><div><div class="brand-cn">黑龙江省电力交易中心</div><div class="brand-en">电力交易服务平台</div></div></div>
  <div class="project-name">黑龙江省电力交易政策规则智能模拟仿真平台(Demo)</div>
</div>
<div class="hero">
  <div class="eyebrow">DIGITAL POLICY COMPUTATION · 政策规则数字化验证</div>
  <h1>打造智能、严谨的电力交易政策规则模拟仿真平台</h1>
  <p>面向电力交易政策规则场景，自动进行多场景量化分析与仿真模拟，为政策制定和业务验证提供科学可信的直观依据。</p>
  <div class="flow"><span>政策文件接入</span><span>公式与变量识别</span><span>计算规则代码化</span><span>时序场景仿真</span><span>政策版本对比</span></div>
</div>
<div class="value-grid">
  <div class="value-item"><small>当前识别成果</small><strong><span class="value-dot"></span>{formula_count} 个计算公式</strong></div>
  <div class="value-item"><small>智能解析引擎</small><strong><span class="value-dot"></span>规则解析模型</strong></div>
  <div class="value-item"><small>分析能力</small><strong><span class="value-dot"></span>时序仿真 · 版本对比</strong></div>
  <div class="value-item"><small>系统状态</small><strong><span class="value-dot"></span>{service_status}</strong></div>
</div>
""",
    unsafe_allow_html=True,
)

build_tab, time_tab, compare_tab = st.tabs(["政策解析与代码生成","时序仿真","政策版本对比"])
with build_tab:
    st.markdown('<div class="section"><span class="step">01</span>上传政策文件</div>',unsafe_allow_html=True)
    upload_area = st.container()
    with upload_area:
        uploaded=st.file_uploader("上传 Word",type=["docx"],label_visibility="collapsed")
        if uploaded:
            raw=uploaded.getvalue(); fp=hashlib.sha256(raw).hexdigest()[:16] + "-omml-v1"
            if fp != st.session_state.fingerprint:
                try: text, preview, word_formulas=read_docx(raw)
                except Exception as exc: st.error(f"Word 文件读取失败：{exc}")
                else:
                    if not text: st.warning("没有读取到可解析的文字。")
                    else:
                        if isinstance(st.session_state.time_result,pd.DataFrame):
                            st.session_state.baseline={"file":st.session_state.file,"formula":formula_label(st.session_state.extraction),"formulas":formula_entries(st.session_state.extraction),"time_meta":dict(st.session_state.time_meta),"data":st.session_state.time_result.copy()}
                        st.session_state.update(text=text,preview=preview,word_formulas=word_formulas,file=uploaded.name,fingerprint=fp,extraction=None,code=None,result=None,simulation_meta={},time_result=None,time_meta={})
                        st.success(f"已读取 {uploaded.name}，检测到 {len(word_formulas)} 个 Word 公式。")
    if st.session_state.text:
        with st.expander("查看提取的政策原文"):
            st.text_area("原文",st.session_state.preview,height=220,label_visibility="collapsed")
            if st.session_state.word_formulas:
                st.caption(f"已从 Word OMML 数学对象中提取 {len(st.session_state.word_formulas)} 个公式；标记位置与上方原文一致。")
                with st.expander("预览 Word 原始公式", expanded=False):
                    for index, mathml in enumerate(st.session_state.word_formulas, 1):
                        st.markdown(f"**公式 {index}**")
                        st.markdown(mathml, unsafe_allow_html=True)
        if st.button("✨ 智能解析政策并生成代码",use_container_width=True):
            try:
                with st.status("正在理解政策规则…",expanded=True) as status:
                    st.write("识别公式、变量与依赖关系")
                    ext, generated_code = parse_policy_cached(st.session_state.text, st.session_state.fingerprint, config.LLM_MODEL)
                    st.write("校验计算顺序")
                    st.write("生成可执行计算代码")
                    st.session_state.extraction=ext; st.session_state.code=generated_code
                    status.update(label="解析与代码生成完成",state="complete",expanded=False)
            except Exception as exc: st.error(f"处理失败：{type(exc).__name__}: {exc}")
    if st.session_state.code:
        st.markdown('<div class="section"><span class="step">02</span>规则识别结果</div>',unsafe_allow_html=True)
        left,right=st.columns(2,gap="large"); fs=st.session_state.extraction.get("formulas",[])
        with left:
            st.markdown(f'<div class="formula"><small>识别到 {len(fs)} 个计算公式</small></div>',unsafe_allow_html=True)
            if fs:
                selected_index = st.selectbox("选择公式", range(len(fs)), format_func=lambda i: f"{fs[i].get('id', i+1)} · {fs[i].get('name', '计算公式')}", key="rule_formula_index")
                latex = _clean_latex(fs[selected_index].get("latex") or "")
                try:
                    st.latex(latex)
                except Exception:
                    st.code(latex, language=None)
        rows=[{"符号":v.get("symbol",""),"名称":v.get("name",""),"含义":v.get("description",""),"角色":v.get("role","")} for f in fs for v in f.get("variables",[])]
        unique_rows = list({_symbol_key(row["符号"]): row for row in rows if row["符号"]}.values())
        with right: render_variable_table(unique_rows, code_symbol_mapping(st.session_state.code))
        st.markdown('<div class="section"><span class="step">03</span>自动生成的计算代码</div>',unsafe_allow_html=True)
        code_fs=st.session_state.code.get("formulas",[])
        source_by_id = {f.get("id"): f for f in fs}
        if code_fs:
            selected_code_index = st.selectbox(
                "选择需要查看的代码公式",
                range(len(code_fs)),
                format_func=lambda i: f"{code_fs[i].get('id', i+1)} · {source_by_id.get(code_fs[i].get('id'), {}).get('name', '计算公式')} · {code_fs[i].get('entry_function', '')}",
                key="code_formula_index",
            )
            generated = code_fs[selected_code_index]
            source = source_by_id.get(generated.get("id"), {})
            meta1, meta2, meta3 = st.columns(3)
            meta1.markdown(f'<div class="metric"><small>公式 ID</small><strong style="font-size:16px">{generated.get("id", "—")}</strong></div>', unsafe_allow_html=True)
            meta2.markdown(f'<div class="metric"><small>政策公式名称</small><strong style="font-size:16px">{source.get("name", "—")}</strong></div>', unsafe_allow_html=True)
            meta3.markdown(f'<div class="metric"><small>执行入口函数</small><strong style="font-size:16px">{generated.get("entry_function", "—")}</strong></div>', unsafe_allow_html=True)
            st.markdown("**对应的政策公式**")
            st.latex(_clean_latex(source.get("latex", "")))
            with st.expander("查看政策符号与执行变量映射", expanded=True):
                render_code_mapping(generated)
            st.code(generated.get("code", ""), language="python", line_numbers=True)

if False:  # Legacy parameter-sensitivity UI retained temporarily but intentionally disabled.
    if not st.session_state.code: st.info("请先上传文件并完成政策解析。",icon="ℹ️")
    else:
        all_code = st.session_state.code.get("formulas", [])
        source_by_id = {f.get("id"): f for f in (st.session_state.extraction or {}).get("formulas", [])}
        st.markdown('<div class="section"><span class="step">04</span>选择仿真公式与参数</div>',unsafe_allow_html=True)
        target_index = st.selectbox(
            "目标政策公式",
            range(len(all_code)),
            format_func=lambda i: f"{all_code[i].get('id')} · {source_by_id.get(all_code[i].get('id'), {}).get('name', '计算公式')}",
            key="simulation_formula_index",
        )
        target = all_code[target_index]
        is_total_formula = target.get("id") == "total_execution_deviation_profit"
        source = source_by_id.get(target.get("id"), {})
        st.markdown('<div class="card"><b>当前仿真公式</b></div>', unsafe_allow_html=True)
        st.latex(_clean_latex(source.get("latex", "")))

        selected_code = formula_subset(st.session_state.code, target.get("id"))
        leaves, all_outputs = variables(selected_code)
        target_outputs = target.get("output_params", [])
        output_index = st.selectbox(
            "观察结果指标",
            range(len(target_outputs)),
            format_func=lambda i: f"{target_outputs[i].get('name') or target_outputs[i].get('python_name')} · {target_outputs[i].get('symbol', '')}",
            key=f"simulation_output_{target.get('id')}",
        ) if target_outputs else None
        selected_output = target_outputs[output_index] if target_outputs else {}

        numeric_leaves = [v for v in leaves if v.get("kind") != "function"]
        if not numeric_leaves:
            st.warning("该公式没有可用于横轴扫描的数值输入变量。")
            scan_variable = None
        else:
            scan_index = st.selectbox(
                "横轴扫描变量（仅此变量按范围变化）",
                range(len(numeric_leaves)),
                format_func=lambda i: f"{numeric_leaves[i].get('name') or numeric_leaves[i].get('python_name')} · {numeric_leaves[i].get('symbol', '')}",
                key=f"simulation_scan_{target.get('id')}",
            )
            scan_variable = numeric_leaves[scan_index]

        fixed_inputs: dict[str, Any] = {}
        scan_range = {"low": 0.0, "high": 1.0, "step": 0.1}
        if scan_variable:
            st.markdown("#### 横轴变量范围")
            r1, r2, r3 = st.columns(3)
            scan_name = scan_variable["python_name"]
            scan_range = {
                "low": r1.number_input("最小值", value=0.0, key=f"sim_lo_{target.get('id')}_{scan_name}", format="%.6f"),
                "high": r2.number_input("最大值", value=1.0, key=f"sim_hi_{target.get('id')}_{scan_name}", format="%.6f"),
                "step": r3.number_input("步长", value=0.1, min_value=0.000001, key=f"sim_step_{target.get('id')}_{scan_name}", format="%.6f"),
            }
            st.caption(f"横轴：{scan_variable.get('name') or scan_name}　政策符号：{scan_variable.get('symbol', '')}　执行变量：{scan_name}")

        fixed_leaves = [v for v in leaves if not scan_variable or v["python_name"] != scan_variable["python_name"]]
        if fixed_leaves:
            st.markdown("#### 其他输入参数（仿真期间保持固定）")
            cols = st.columns(min(3, max(1, len(fixed_leaves))))
            for i, variable in enumerate(fixed_leaves):
                name = variable["python_name"]
                label = variable.get("name") or variable.get("symbol") or name
                with cols[i % len(cols)]:
                    with st.container(border=True):
                        st.markdown(f"**{label}**")
                        symbol = _clean_latex(variable.get("symbol", ""))
                        if symbol: st.markdown(f"${symbol}$")
                        st.caption(f"执行变量：{name}")
                        if variable.get("kind") == "function":
                            st.caption("函数形式：C(P) = a + bP")
                            a_value = st.number_input("常数项 a", value=100.0, key=f"sim_a_{target.get('id')}_{name}")
                            b_value = st.number_input("一次项 b", value=0.4, key=f"sim_b_{target.get('id')}_{name}")
                            fixed_inputs[name] = lambda p, a=a_value, b=b_value: a + b * np.asarray(p, dtype=float)
                        else:
                            fixed_inputs[name] = st.number_input("固定值", value=1.0, key=f"sim_fixed_{target.get('id')}_{name}", format="%.6f")

        st.markdown("#### 仿真方式")
        simulation_mode = st.radio(
            "选择计算方式",
            ["确定性参数扫描", "多参数随机扰动（Monte Carlo）"],
            horizontal=True,
            key=f"simulation_mode_{target.get('id')}",
        )
        random_config = None
        random_candidates = [v for v in fixed_leaves if v.get("kind") != "function"]
        scenario_count = 1
        if simulation_mode == "多参数随机扰动（Monte Carlo）":
            if not random_candidates:
                st.warning("当前公式没有可随机扰动的固定数值参数；请将其他变量设为横轴，或选择包含更多输入的公式。")
            else:
                random_names = st.multiselect(
                    "选择同时随机变化的参数（可多选）",
                    options=[v["python_name"] for v in random_candidates],
                    format_func=lambda name: next((v.get("name") or name for v in random_candidates if v["python_name"] == name), name),
                    default=[random_candidates[0]["python_name"]],
                    key=f"random_variables_{target.get('id')}",
                )
                random_variables = []
                if random_names:
                    st.markdown("**分别设置各参数的波动标准差**")
                    std_columns = st.columns(min(3, len(random_names)))
                    for index, random_name in enumerate(random_names):
                        variable = next(v for v in random_candidates if v["python_name"] == random_name)
                        with std_columns[index % len(std_columns)]:
                            std_percent = st.number_input(
                                f"{variable.get('name') or random_name}（%）",
                                min_value=0.1,
                                max_value=100.0,
                                value=10.0,
                                step=1.0,
                                key=f"random_std_{target.get('id')}_{random_name}",
                            )
                        random_variables.append({
                            "python_name": random_name,
                            "name": variable.get("name") or random_name,
                            "std_percent": std_percent,
                        })
                    mc1, mc2 = st.columns(2)
                    scenario_count = int(mc1.number_input("随机场景数", min_value=5, max_value=100, value=20, step=5, key=f"random_scenarios_{target.get('id')}"))
                    random_seed = int(mc2.number_input("随机种子", min_value=0, value=2026, step=1, key=f"random_seed_{target.get('id')}"))
                    random_config = {
                        "variables": random_variables,
                        "scenarios": scenario_count,
                        "seed": random_seed,
                    }
                    st.caption("每个横轴点都会对所有选中参数联合采样；目前按相互独立的正态分布处理，随机种子相同时结果可复现。")

        sweep_values = values(**scan_range) if scan_variable else []
        total_points = len(sweep_values) * scenario_count
        dependency_count = max(0, len(selected_code.get("formulas", [])) - 1)
        a, b, c = st.columns(3)
        for col, label, value in [(a, "依赖公式", dependency_count), (b, "总计算次数", total_points), (c, "目标输出", selected_output.get("python_name", "—"))]:
            col.markdown(f'<div class="metric"><small>{label}</small><strong style="font-size:18px">{value}</strong></div>', unsafe_allow_html=True)
        st.write("")
        disabled = not scan_variable or not selected_output or not sweep_values or total_points > 5000 or (simulation_mode == "多参数随机扰动（Monte Carlo）" and not random_config)
        if total_points > 5000:
            st.warning("总计算次数超过 5,000，请减少场景数、增大步长或缩小范围。")
        if st.button("▶ 运行并生成曲线", disabled=disabled, use_container_width=True):
            try:
                with st.spinner(f"正在执行目标公式及 {dependency_count} 个依赖公式…"):
                    st.session_state.result = run_sweep(selected_code, leaves, scan_variable["python_name"], sweep_values, fixed_inputs, random_config)
                    st.session_state.simulation_meta = {
                        "formula_id": target.get("id"),
                        "formula_name": source.get("name", target.get("id")),
                        "x": scan_variable["python_name"],
                        "x_name": scan_variable.get("name") or scan_variable["python_name"],
                        "y": selected_output.get("python_name"),
                        "y_name": selected_output.get("name") or selected_output.get("python_name"),
                        "mode": simulation_mode,
                        "random_variable": "、".join(v["name"] for v in (random_config or {}).get("variables", [])),
                    }
            except Exception as exc: st.error(f"仿真失败：{type(exc).__name__}: {exc}")
        if isinstance(st.session_state.result,pd.DataFrame):
            df=st.session_state.result; st.markdown('<div class="section"><span class="step">05</span>计算结果与趋势分析</div>',unsafe_allow_html=True)
            st.success(f"计算完成：共 {len(df):,} 组参数。")
            dt,ct=st.tabs(["结果数据表","交互式趋势图"])
            with dt:
                st.dataframe(df,use_container_width=True,height=430,hide_index=True)
                st.download_button("下载 CSV 结果",df.to_csv(index=False).encode("utf-8-sig"),"simulation_results.csv","text/csv")
            with ct:
                meta = st.session_state.get("simulation_meta", {})
                x, y = meta.get("x"), meta.get("y")
                if x in df.columns and y in df.columns:
                    chart_df = df[df.get("运行状态", "成功") == "成功"].sort_values(x)
                    if meta.get("mode") == "多参数随机扰动（Monte Carlo）" and "随机场景" in chart_df.columns:
                        aggregate = chart_df.groupby(x)[y].agg(
                            mean="mean",
                            p10=lambda s: s.quantile(0.10),
                            p90=lambda s: s.quantile(0.90),
                        ).reset_index()
                        fig = go.Figure()
                        for scenario, scenario_df in chart_df.groupby("随机场景"):
                            fig.add_trace(go.Scatter(x=scenario_df[x], y=scenario_df[y], mode="lines", line=dict(color="rgba(0,140,116,.13)", width=1), name=f"场景 {scenario}", showlegend=False, hoverinfo="skip"))
                        fig.add_trace(go.Scatter(x=aggregate[x], y=aggregate["p90"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
                        fig.add_trace(go.Scatter(x=aggregate[x], y=aggregate["p10"], mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(0,140,116,.18)", name="P10–P90 区间"))
                        fig.add_trace(go.Scatter(x=aggregate[x], y=aggregate["mean"], mode="lines+markers", line=dict(color="#008c74", width=3), marker=dict(size=6, color="#c9a75d"), name="场景均值"))
                        chart_title = f"随机扰动 {meta.get('random_variable', '')}：均值与 P10–P90 区间"
                    else:
                        fig = px.line(chart_df, x=x, y=y, markers=True, template="plotly_white", color_discrete_sequence=["#008c74"])
                        fig.update_traces(line=dict(width=3), marker=dict(size=7))
                        chart_title = f"{meta.get('formula_name', '')}：{meta.get('y_name', y)} 随 {meta.get('x_name', x)} 的变化"
                    fig.update_layout(template="plotly_white", height=520, title=chart_title, xaxis_title=meta.get("x_name", x), yaxis_title=meta.get("y_name", y), hovermode="x unified", margin=dict(l=20,r=20,t=60,b=20))
                    st.plotly_chart(style_chart(fig),use_container_width=True)
                else: st.warning("目标输出没有形成可绘制的数值结果，请检查生成代码和参数。")

with time_tab:
    if not st.session_state.code:
        st.info("请先上传文件并完成政策解析。", icon="ℹ️")
    else:
        all_code = st.session_state.code.get("formulas", [])
        source_by_id = {f.get("id"): f for f in (st.session_state.extraction or {}).get("formulas", [])}
        st.markdown('<div class="section"><span class="step">T1</span>选择时序仿真目标</div>', unsafe_allow_html=True)
        target_index = st.selectbox(
            "目标政策公式",
            range(len(all_code)),
            format_func=lambda i: f"{all_code[i].get('id')} · {source_by_id.get(all_code[i].get('id'), {}).get('name', '计算公式')}",
            key="time_formula_index",
        )
        target = all_code[target_index]
        is_total_formula = target.get("id") == "total_execution_deviation_profit"
        source = source_by_id.get(target.get("id"), {})
        selected_code = formula_subset(st.session_state.code, target.get("id"))
        leaves, _ = variables(selected_code)
        leaves = sorted(leaves, key=stable_variable_sort_key)
        deviation_set_variables = [variable for variable in leaves if is_deviation_period_set(variable)]
        allowed_rate_variables = [variable for variable in leaves if is_allowed_deviation_rate(variable)]
        needs_deviation_logic = bool(deviation_set_variables) or is_total_formula
        automatically_derived_names = {
            variable["python_name"]
            for variable in deviation_set_variables + (allowed_rate_variables if needs_deviation_logic else [])
        }
        editable_leaves = [variable for variable in leaves if variable["python_name"] not in automatically_derived_names]
        target_outputs = target.get("output_params", [])
        output_index = st.selectbox(
            "观察结果指标",
            range(len(target_outputs)),
            format_func=lambda i: f"{target_outputs[i].get('name') or target_outputs[i].get('python_name')} · {target_outputs[i].get('symbol', '')}",
            key=f"time_output_{target.get('id')}",
        ) if target_outputs else None
        selected_output = target_outputs[output_index] if target_outputs else {}
        st.latex(_clean_latex(source.get("latex", "")))

        st.markdown('<div class="section"><span class="step">T2</span>设置时间轴与输入序列</div>', unsafe_allow_html=True)
        time1, time2, time3, time4 = st.columns(4)
        start_date = time1.date_input("开始日期", value=pd.Timestamp.now().date(), key=f"time_start_{target.get('id')}")
        interval_minutes = int(time2.selectbox("时间间隔", [5, 15, 30, 60], index=1, format_func=lambda value: f"{value} 分钟", key=f"time_interval_{target.get('id')}"))
        periods = int(time3.number_input("时段数量", min_value=2, max_value=1000, value=96, step=1, key=f"time_periods_{target.get('id')}"))
        random_seed = int(time4.number_input("随机种子", min_value=0, value=2026, step=1, key=f"time_seed_{target.get('id')}"))
        timestamps = pd.date_range(start=pd.Timestamp(start_date), periods=periods, freq=f"{interval_minutes}min")
        supplied_by_python: dict[str, Any] = {}
        preview_data: dict[str, Any] = {"时间": timestamps}
        scenario_inputs: list[dict[str, Any]] = []

        allowed_deviation_percent: float | None = None
        if needs_deviation_logic:
            threshold1, threshold2 = st.columns([1, 2])
            with threshold1:
                allowed_deviation_percent = float(st.number_input(
                    "允许偏差率 M2（%）",
                    min_value=0.0,
                    max_value=100.0,
                    value=5.0,
                    step=0.5,
                    key=f"time_allowed_deviation_{target.get('id')}",
                ))
            with threshold2:
                st.info("执行偏差时段集合 D 由系统自动判定：偏差率超过 M2 且指令功率不为 0 时记为 1，否则记为 0。")

        input_columns = st.columns(min(3, max(1, len(editable_leaves))))
        for index, variable in enumerate(editable_leaves):
            name = variable["python_name"]
            label = variable.get("name") or variable.get("symbol") or name
            with input_columns[index % len(input_columns)]:
                with st.container(border=True):
                    st.markdown(f"**{label}**")
                    symbol = _clean_latex(variable.get("symbol", ""))
                    if symbol:
                        st.markdown(f"${symbol}$")
                    st.caption(f"执行变量：{name} · 类型：{variable.get('kind', 'scalar')}")
                    if variable.get("kind") == "function":
                        st.caption("函数形式：C(P) = a + bP")
                        a_value = st.number_input("常数项 a", value=100.0, key=f"time_a_{target.get('id')}_{name}")
                        b_value = st.number_input("一次项 b", value=0.4, key=f"time_b_{target.get('id')}_{name}")
                        supplied_by_python[name] = lambda p, a=a_value, b=b_value: a + b * np.asarray(p, dtype=float)
                        scenario_inputs.append({"variable": stable_variable_identity(variable), "mode": "function", "a": float(a_value), "b": float(b_value)})
                        continue

                    default_mode = "周期 + 随机" if variable.get("kind") == "array" else "固定值"
                    mode = st.selectbox(
                        "序列类型",
                        ["固定值", "周期变化", "随机波动", "周期 + 随机"],
                        index=["固定值", "周期变化", "随机波动", "周期 + 随机"].index(default_mode),
                        key=f"time_mode_{target.get('id')}_{name}",
                    )
                    base = st.number_input("基准值", value=suggested_value(variable), key=f"time_base_{target.get('id')}_{name}", format="%.6f")
                    amplitude = 0.0
                    noise = 0.0
                    if mode in {"周期变化", "周期 + 随机"}:
                        amplitude = st.number_input("周期振幅（%）", min_value=0.0, max_value=100.0, value=10.0, step=1.0, key=f"time_amp_{target.get('id')}_{name}")
                    if mode in {"随机波动", "周期 + 随机"}:
                        noise = st.number_input("随机标准差（%）", min_value=0.0, max_value=100.0, value=3.0, step=1.0, key=f"time_noise_{target.get('id')}_{name}")
                    if mode == "固定值" and variable.get("kind") != "array":
                        supplied_by_python[name] = base
                        preview_data[name] = np.full(periods, base)
                    else:
                        phase, variable_rng = stable_series_randomness(random_seed, variable)
                        series = make_time_series(base, mode, amplitude, noise, periods, phase, variable_rng)
                        supplied_by_python[name] = series.tolist()
                        preview_data[name] = series
                    scenario_inputs.append({
                        "variable": stable_variable_identity(variable),
                        "mode": mode,
                        "base": float(base),
                        "amplitude_percent": float(amplitude),
                        "noise_percent": float(noise),
                    })

        deviation_masks_by_group: dict[str, np.ndarray] = {}
        deviation_judgements_by_group: dict[str, pd.DataFrame] = {}
        deviation_judgement: pd.DataFrame | None = None
        deviation_derivation_error = ""
        if is_total_formula:
            st.markdown("#### 六种计算模式的执行偏差判定场景")
            st.caption("每种模式分别生成指令功率和实际功率，并分别计算自己的执行偏差时段集合 D。")
            scenario_tabs = st.tabs([item[1] for item in DEVIATION_MODE_SCENARIOS])
            threshold_fraction = float(allowed_deviation_percent or 0.0) / 100.0
            for scenario_tab, (group_key, group_label, default_base, default_amplitude, default_instruction_noise, default_deviation_noise) in zip(scenario_tabs, DEVIATION_MODE_SCENARIOS):
                with scenario_tab:
                    setting1, setting2, setting3, setting4 = st.columns(4)
                    setting1.markdown(
                        '<div style="height:58px;overflow:hidden">'
                        '<div style="font-weight:600;color:#33413f;line-height:24px">指令功率基准值（MW）</div>'
                        '<div style="color:#7b8986;font-size:12px;line-height:22px;white-space:nowrap">P<sub>指令,t</sub> = P<sub>0</sub> + 周期项 + 随机项</div>'
                        '</div>',
                        unsafe_allow_html=True,
                    )
                    instruction_base = float(setting1.number_input(
                        "指令功率基准值（MW）",
                        value=default_base,
                        key=f"six_mode_base_{target.get('id')}_{group_key}",
                        format="%.3f",
                        label_visibility="collapsed",
                    ))
                    setting2.markdown(
                        '<div style="height:58px;overflow:hidden">'
                        '<div style="font-weight:600;color:#33413f;line-height:24px">指令功率周期振幅（%）</div>'
                        '<div style="color:#7b8986;font-size:12px;line-height:22px;white-space:nowrap">周期项 = P<sub>0</sub> × A × sin(2πt/T + φ)</div>'
                        '</div>',
                        unsafe_allow_html=True,
                    )
                    instruction_amplitude = float(setting2.number_input(
                        "指令功率周期振幅（%）",
                        min_value=0.0,
                        max_value=100.0,
                        value=default_amplitude,
                        step=1.0,
                        key=f"six_mode_amp_{target.get('id')}_{group_key}",
                        label_visibility="collapsed",
                    ))
                    setting3.markdown(
                        '<div style="height:58px;overflow:hidden">'
                        '<div style="font-weight:600;color:#33413f;line-height:24px">指令功率随机标准差（%）</div>'
                        '<div style="color:#7b8986;font-size:12px;line-height:22px;white-space:nowrap">随机项 ~ N(0, (P<sub>0</sub>σ)²)</div>'
                        '</div>',
                        unsafe_allow_html=True,
                    )
                    instruction_noise = float(setting3.number_input(
                        "指令功率随机标准差（%）",
                        min_value=0.0,
                        max_value=100.0,
                        value=default_instruction_noise,
                        step=0.5,
                        key=f"six_mode_instruction_noise_{target.get('id')}_{group_key}",
                        label_visibility="collapsed",
                    ))
                    setting4.markdown(
                        '<div style="height:58px;overflow:hidden">'
                        '<div style="font-weight:600;color:#33413f;line-height:24px">实际执行偏差标准差（%）</div>'
                        '<div style="color:#7b8986;font-size:12px;line-height:22px;white-space:nowrap">P<sub>实际,t</sub> = P<sub>指令,t</sub> × (1 + ε<sub>t</sub>)，ε<sub>t</sub> ~ N(0, σ²)</div>'
                        '</div>',
                        unsafe_allow_html=True,
                    )
                    execution_deviation_noise = float(setting4.number_input(
                        "实际执行偏差标准差（%）",
                        min_value=0.0,
                        max_value=100.0,
                        value=default_deviation_noise,
                        step=0.5,
                        key=f"six_mode_actual_noise_{target.get('id')}_{group_key}",
                        label_visibility="collapsed",
                    ))

                    instruction_variable = {
                        "python_name": f"__{group_key}_instruction_power",
                        "symbol": f"P_{{指令,{group_key},t}}",
                        "name": f"{group_label}指令功率",
                        "kind": "array",
                    }
                    actual_deviation_variable = {
                        "python_name": f"__{group_key}_actual_deviation",
                        "symbol": f"epsilon_{{{group_key},t}}",
                        "name": f"{group_label}实际执行偏差",
                        "kind": "array",
                    }
                    instruction_phase, instruction_rng = stable_series_randomness(random_seed, instruction_variable)
                    instruction_series = make_time_series(
                        instruction_base,
                        "周期 + 随机",
                        instruction_amplitude,
                        instruction_noise,
                        periods,
                        instruction_phase,
                        instruction_rng,
                    )
                    _, actual_rng = stable_series_randomness(random_seed, actual_deviation_variable)
                    execution_deviation = actual_rng.normal(0.0, execution_deviation_noise / 100.0, periods)
                    actual_series = np.maximum(instruction_series * (1.0 + execution_deviation), 0.0)
                    valid_instruction = np.isfinite(instruction_series) & (np.abs(instruction_series) > 1e-12)
                    deviation_rate = np.zeros(periods, dtype=float)
                    deviation_rate[valid_instruction] = (
                        np.abs(actual_series[valid_instruction] - instruction_series[valid_instruction])
                        / np.abs(instruction_series[valid_instruction])
                    )
                    deviation_mask = valid_instruction & np.isfinite(actual_series) & (deviation_rate > threshold_fraction)
                    deviation_masks_by_group[group_key] = deviation_mask
                    judgement = pd.DataFrame({
                        "时间": timestamps,
                        "主体类型/计算模式": group_label,
                        "指令功率": instruction_series,
                        "实际功率": actual_series,
                        "执行偏差率（%）": deviation_rate * 100.0,
                        "允许偏差率 M2（%）": float(allowed_deviation_percent or 0.0),
                        "是否为执行偏差时段": np.where(deviation_mask, "是", "否"),
                        "D": deviation_mask.astype(int),
                    })
                    deviation_judgements_by_group[group_key] = judgement
                    preview_data[f"{group_label}·指令功率"] = instruction_series
                    preview_data[f"{group_label}·实际功率"] = actual_series
                    preview_data[f"{group_label}·D"] = deviation_mask.astype(int)
                    scenario_inputs.append({
                        "variable": group_key,
                        "mode": "双功率自动判定 D",
                        "instruction_base": instruction_base,
                        "instruction_amplitude_percent": instruction_amplitude,
                        "instruction_noise_percent": instruction_noise,
                        "execution_deviation_std_percent": execution_deviation_noise,
                        "allowed_deviation_percent": float(allowed_deviation_percent or 0.0),
                    })

                    metric1, metric2, metric3 = st.columns(3)
                    metric1.metric("执行偏差时段", f"{int(deviation_mask.sum())} / {periods}")
                    metric2.metric("平均指令功率", f"{float(np.mean(instruction_series)):,.2f} MW")
                    metric3.metric("平均实际功率", f"{float(np.mean(actual_series)):,.2f} MW")
                    mode_preview = judgement[["时间", "指令功率", "实际功率"]].melt(
                        id_vars="时间", var_name="功率类型", value_name="功率（MW）"
                    )
                    mode_fig = px.line(
                        mode_preview,
                        x="时间",
                        y="功率（MW）",
                        color="功率类型",
                        title=f"{group_label}指令功率与实际功率时序对比",
                        template="plotly_white",
                        color_discrete_map={"指令功率": "#8a9a96", "实际功率": "#008c74"},
                    )
                    mode_fig.update_layout(height=350, margin=dict(l=20, r=20, t=55, b=20), hovermode="x unified")
                    st.plotly_chart(style_chart(mode_fig), use_container_width=True)
                    with st.expander(f"查看{group_label}偏差时段判定明细", expanded=False):
                        st.dataframe(judgement, use_container_width=True, height=360, hide_index=True)

            representative_mask = next(iter(deviation_masks_by_group.values()), np.zeros(periods, dtype=bool))
            for variable in deviation_set_variables:
                supplied_by_python[variable["python_name"]] = representative_mask.tolist()
                preview_data[variable["python_name"]] = representative_mask.astype(int)
            for variable in allowed_rate_variables:
                supplied_by_python[variable["python_name"]] = threshold_fraction
                preview_data[variable["python_name"]] = np.full(periods, threshold_fraction)

        elif deviation_set_variables:
            role_variables: dict[str, list[dict]] = {"actual": [], "instruction": []}
            for variable in editable_leaves:
                role = power_series_role(variable)
                if role:
                    role_variables[role].append(variable)

            def role_priority(variable: dict) -> tuple[int, str]:
                text = variable_search_text(variable)
                score = 0
                if variable.get("kind") == "array":
                    score += 20
                if any(keyword in text for keyword in ("p_shiji", "p_zhiling", "实际功率", "指令功率")):
                    score += 100
                if any(keyword in text for keyword in ("电量", "energy", "q_")):
                    score -= 80
                return (-score, stable_variable_identity(variable))

            actual_variable = sorted(role_variables["actual"], key=role_priority)[0] if role_variables["actual"] else None
            instruction_variable = sorted(role_variables["instruction"], key=role_priority)[0] if role_variables["instruction"] else None
            actual_series = as_period_array(supplied_by_python.get(actual_variable["python_name"]), periods) if actual_variable else None
            instruction_series = as_period_array(supplied_by_python.get(instruction_variable["python_name"]), periods) if instruction_variable else None

            missing_sources: list[tuple[str, str, float, float, float]] = []
            if actual_series is None:
                missing_sources.append(("actual", "实际发电功率（偏差判定）", 300.0, 12.0, 6.0))
            if instruction_series is None:
                missing_sources.append(("instruction", "指令/中标出力功率（偏差判定）", 300.0, 10.0, 2.0))
            if missing_sources:
                st.warning("政策解析结果未完整提供偏差判定所需功率序列，已自动补充专用仿真输入。")
                source_columns = st.columns(len(missing_sources))
                for source_column, (role, label, default_base, default_amplitude, default_noise) in zip(source_columns, missing_sources):
                    synthetic_name = f"__deviation_{role}_power"
                    synthetic_variable = {
                        "python_name": synthetic_name,
                        "symbol": "P_{实际,i,t}" if role == "actual" else "P_{指令,i,t}",
                        "name": label,
                        "kind": "array",
                    }
                    with source_column:
                        with st.container(border=True):
                            st.markdown(f"**{label}**")
                            st.markdown(f"${synthetic_variable['symbol']}$")
                            st.caption("系统补充的执行偏差时段判定输入")
                            source_mode = st.selectbox(
                                "序列类型",
                                ["固定值", "周期变化", "随机波动", "周期 + 随机"],
                                index=3,
                                key=f"time_mode_{target.get('id')}_{synthetic_name}",
                            )
                            source_base = st.number_input(
                                "基准值（MW）",
                                value=default_base,
                                key=f"time_base_{target.get('id')}_{synthetic_name}",
                                format="%.6f",
                            )
                            source_amplitude = 0.0
                            source_noise = 0.0
                            if source_mode in {"周期变化", "周期 + 随机"}:
                                source_amplitude = st.number_input(
                                    "周期振幅（%）",
                                    min_value=0.0,
                                    max_value=100.0,
                                    value=default_amplitude,
                                    step=1.0,
                                    key=f"time_amp_{target.get('id')}_{synthetic_name}",
                                )
                            if source_mode in {"随机波动", "周期 + 随机"}:
                                source_noise = st.number_input(
                                    "随机标准差（%）",
                                    min_value=0.0,
                                    max_value=100.0,
                                    value=default_noise,
                                    step=1.0,
                                    key=f"time_noise_{target.get('id')}_{synthetic_name}",
                                )
                            phase, source_rng = stable_series_randomness(random_seed, synthetic_variable)
                            source_series = make_time_series(
                                float(source_base),
                                source_mode,
                                float(source_amplitude),
                                float(source_noise),
                                periods,
                                phase,
                                source_rng,
                            )
                    supplied_by_python[synthetic_name] = source_series.tolist()
                    preview_data[synthetic_name] = source_series
                    scenario_inputs.append({
                        "variable": stable_variable_identity(synthetic_variable),
                        "mode": source_mode,
                        "base": float(source_base),
                        "amplitude_percent": float(source_amplitude),
                        "noise_percent": float(source_noise),
                        "purpose": "自动判定执行偏差时段",
                    })
                    if role == "actual":
                        actual_variable = synthetic_variable
                        actual_series = source_series
                    else:
                        instruction_variable = synthetic_variable
                        instruction_series = source_series

            if actual_series is None or instruction_series is None:
                deviation_derivation_error = "未找到可用于自动判定的实际功率和指令功率序列，请检查变量识别结果。"
                deviation_mask = np.zeros(periods, dtype=bool)
                deviation_rate = np.zeros(periods, dtype=float)
            else:
                valid_instruction = np.isfinite(instruction_series) & (np.abs(instruction_series) > 1e-12)
                deviation_rate = np.zeros(periods, dtype=float)
                deviation_rate[valid_instruction] = (
                    np.abs(actual_series[valid_instruction] - instruction_series[valid_instruction])
                    / np.abs(instruction_series[valid_instruction])
                )
                threshold_fraction = float(allowed_deviation_percent or 0.0) / 100.0
                deviation_mask = valid_instruction & np.isfinite(actual_series) & (deviation_rate > threshold_fraction)
                deviation_judgement = pd.DataFrame({
                    "时间": timestamps,
                    "实际功率": actual_series,
                    "指令功率": instruction_series,
                    "执行偏差率（%）": deviation_rate * 100.0,
                    "允许偏差率 M2（%）": float(allowed_deviation_percent or 0.0),
                    "是否为执行偏差时段": np.where(deviation_mask, "是", "否"),
                    "D": deviation_mask.astype(int),
                })

            for variable in deviation_set_variables:
                name = variable["python_name"]
                supplied_by_python[name] = deviation_mask.tolist()
                preview_data[name] = deviation_mask.astype(int)
                scenario_inputs.append({
                    "variable": stable_variable_identity(variable),
                    "mode": "自动判定",
                    "allowed_deviation_percent": float(allowed_deviation_percent or 0.0),
                    "actual_variable": actual_variable.get("python_name") if actual_variable else None,
                    "instruction_variable": instruction_variable.get("python_name") if instruction_variable else None,
                })
            for variable in allowed_rate_variables:
                name = variable["python_name"]
                supplied_by_python[name] = float(allowed_deviation_percent or 0.0) / 100.0
                preview_data[name] = np.full(periods, float(allowed_deviation_percent or 0.0) / 100.0)

            if deviation_derivation_error:
                st.error(deviation_derivation_error)
            elif deviation_judgement is not None:
                valid_count = int(deviation_mask.sum())
                invalid_command_count = int((np.abs(instruction_series) <= 1e-12).sum())
                judge1, judge2, judge3 = st.columns(3)
                judge1.metric("执行偏差时段", f"{valid_count} / {periods}")
                judge2.metric("非执行偏差时段", periods - valid_count)
                judge3.metric("指令功率为 0 的时段", invalid_command_count)
                with st.expander("查看执行偏差时段自动判定明细", expanded=False):
                    st.dataframe(deviation_judgement, use_container_width=True, height=420, hide_index=True)

        preview_frame = pd.DataFrame(preview_data)
        preview_columns = [column for column in preview_frame.columns if column != "时间"]
        with st.expander("预览输入参数时间序列", expanded=False):
            if preview_columns:
                preview_choice = st.multiselect("选择预览变量", preview_columns, default=preview_columns[:min(3, len(preview_columns))], key=f"time_preview_{target.get('id')}")
                if preview_choice:
                    preview_long = preview_frame.melt(id_vars="时间", value_vars=preview_choice, var_name="变量", value_name="值")
                    preview_fig = px.line(preview_long, x="时间", y="值", color="变量", template="plotly_white")
                    preview_fig.update_layout(height=390, margin=dict(l=20, r=20, t=20, b=20), hovermode="x unified")
                    st.plotly_chart(style_chart(preview_fig), use_container_width=True)

        scenario_config = {
            "start_date": str(start_date),
            "interval_minutes": interval_minutes,
            "periods": periods,
            "random_seed": random_seed,
            "inputs": scenario_inputs,
        }
        scenario_fingerprint = hashlib.sha256(json.dumps(scenario_config, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:12].upper()
        dependency_count = max(0, len(selected_code.get("formulas", [])) - 1)
        info1, info2, info3, info4 = st.columns(4)
        for column, label, value in [(info1, "时段数量", periods), (info2, "依赖公式", dependency_count), (info3, "目标输出", selected_output.get("python_name", "—")), (info4, "场景指纹", scenario_fingerprint)]:
            column.markdown(f'<div class="metric"><small>{label}</small><strong style="font-size:18px">{value}</strong></div>', unsafe_allow_html=True)
        st.write("")
        run_button_label = "▶ 运行主体总额计算" if is_total_formula else "▶ 运行时序仿真"
        run_disabled = not selected_output or bool(deviation_derivation_error)
        if st.button(run_button_label, disabled=run_disabled, use_container_width=True):
            try:
                with st.spinner(f"正在汇总 {periods} 个时段…" if is_total_formula else f"正在计算 {periods} 个时段…"):
                    time_result, failures, display_info = run_time_simulation(
                        selected_code,
                        leaves,
                        supplied_by_python,
                        pd.Timestamp(start_date),
                        periods,
                        interval_minutes,
                        target.get("id", ""),
                        selected_output.get("python_name", ""),
                        deviation_masks_by_group if is_total_formula else None,
                    )
                    st.session_state.time_result = time_result
                    st.session_state.time_meta = {
                        "formula_id": target.get("id"),
                        "formula_name": source.get("name", target.get("id")),
                        "y": display_info.get("series_name") or selected_output.get("python_name"),
                        "y_name": display_info.get("series_label") or selected_output.get("name") or selected_output.get("python_name"),
                        "target_y": selected_output.get("python_name"),
                        "target_name": selected_output.get("name") or selected_output.get("python_name"),
                        "failures": failures,
                        "scenario_fingerprint": scenario_fingerprint,
                        "scenario_config": scenario_config,
                        "display_mode": display_info.get("mode", "time_series"),
                        "aggregate_total": display_info.get("total"),
                        "included_components": display_info.get("included_components", []),
                        "missing_components": display_info.get("missing_components", []),
                        "component_columns": display_info.get("component_columns", {}),
                        "component_totals": display_info.get("component_totals", {}),
                        "component_period_counts": display_info.get("component_period_counts", {}),
                        "selected_period_count": display_info.get("selected_period_count"),
                        "selector_warning": display_info.get("selector_warning", ""),
                    }
            except Exception as exc:
                st.error(f"时序仿真失败：{type(exc).__name__}: {exc}")

        if isinstance(st.session_state.time_result, pd.DataFrame):
            time_df = st.session_state.time_result
            time_meta = st.session_state.time_meta
            is_subject_totals = time_meta.get("display_mode") == "subject_totals"
            section_title = "主体总额计算结果" if is_subject_totals else "时序计算结果"
            st.markdown(f'<div class="section"><span class="step">T3</span>{section_title}</div>', unsafe_allow_html=True)
            if time_meta.get("failures"):
                st.error("；".join(time_meta["failures"]))
            y_name = time_meta.get("y")
            tab_labels = ["主体总额对比", "汇总数据表"] if is_subject_totals else ["时序结果曲线", "时序数据表"]
            result_tab, data_tab = st.tabs(tab_labels)
            totals = time_meta.get("component_totals", {}) if is_subject_totals else {}
            period_counts = time_meta.get("component_period_counts", {}) if is_subject_totals else {}
            mode_column = "主体类型/计算模式"
            totals_frame = pd.DataFrame({
                mode_column: list(totals),
                "执行偏差时段数": [period_counts.get(label, 0) for label in totals],
                "执行偏差获利总额": list(totals.values()),
            })
            with result_tab:
                if is_subject_totals:
                    if totals:
                        zero_subjects = totals_frame.loc[
                            np.isclose(totals_frame["执行偏差获利总额"].to_numpy(dtype=float), 0.0, atol=1e-9, rtol=0.0),
                            mode_column,
                        ].tolist()
                        summary1, summary2, summary3 = st.columns(3)
                        summary1.metric("已计算模式", len(totals_frame))
                        summary2.metric("总额为 0 的模式", len(zero_subjects))
                        selected_period_count = time_meta.get("selected_period_count")
                        summary3.metric("六种模式偏差时段合计", selected_period_count if selected_period_count is not None else "—")
                        fig = px.bar(
                            totals_frame,
                            x=mode_column,
                            y="执行偏差获利总额",
                            text_auto=".4s",
                            template="plotly_white",
                            color_discrete_sequence=["#008c74"],
                        )
                        fig.update_layout(height=540, title="四类主体（六种计算模式）执行偏差获利总额", xaxis_title=mode_column, yaxis_title="执行偏差获利总额", margin=dict(l=20, r=20, t=60, b=20))
                        st.plotly_chart(style_chart(fig), use_container_width=True)
                        st.caption("政策最后一式按主体 i 分别对执行偏差时段 t 求和；本图不进行跨主体再次求和。")
                        if time_meta.get("selector_warning"):
                            st.warning(time_meta["selector_warning"])
                        if time_meta.get("missing_components"):
                            st.warning("未识别到以下主体类型/计算模式公式：" + "、".join(time_meta["missing_components"]))
                    else:
                        st.warning("没有识别到可用于按主体汇总的时段获利公式。")
                elif y_name in time_df.columns:
                    if time_meta.get("aggregate_total") is not None:
                        metric_title = "当前场景偏差获利总和"
                        result_values = pd.to_numeric(time_df[y_name], errors="coerce").to_numpy(dtype=float)
                        zero_mask = np.isfinite(result_values) & np.isclose(result_values, 0.0, atol=1e-9, rtol=0.0)
                        metric_total, metric_zero = st.columns(2)
                        metric_total.metric(metric_title, f"{float(time_meta['aggregate_total']):,.4f}")
                        zero_title = "获利为0的时段"
                        metric_zero.metric(zero_title, f"{int(zero_mask.sum())} / {len(time_df)}")
                        if time_meta.get("included_components"):
                            st.caption("已汇总：" + "、".join(time_meta["included_components"]))
                        if time_meta.get("missing_components"):
                            st.warning("未识别到以下组成项：" + "、".join(time_meta["missing_components"]))
                        if zero_mask.any():
                            component_columns = time_meta.get("component_columns", {})
                            detail_columns = ["时间"] + [
                                column for column in component_columns.values() if column in time_df.columns
                            ] + [y_name]
                            # 保持列顺序，同时去除目标列与组成项重名造成的重复。
                            detail_columns = list(dict.fromkeys(detail_columns))
                            zero_details = time_df.loc[zero_mask, detail_columns].copy()
                            zero_details = zero_details.rename(
                                columns={
                                    **{column: label for label, column in component_columns.items()},
                                    y_name: "时段获利",
                                }
                            )
                            with st.expander("查看合计为 0 的具体时点及组成项明细"):
                                st.dataframe(zero_details, use_container_width=True, hide_index=True)
                    fig = px.line(time_df, x="时间", y=y_name, markers=True, template="plotly_white", color_discrete_sequence=["#008c74"])
                    fig.update_traces(line=dict(width=2.7), marker=dict(size=4))
                    chart_suffix = "时序变化"
                    fig.update_layout(height=540, title=f"{time_meta.get('formula_name')}：{time_meta.get('y_name')} {chart_suffix}", xaxis_title="时间", yaxis_title=time_meta.get("y_name"), hovermode="x unified", margin=dict(l=20, r=20, t=60, b=20))
                    st.plotly_chart(style_chart(fig), use_container_width=True)
                else:
                    st.warning("目标输出没有形成完整时间序列，请检查生成代码和输入参数。")
            with data_tab:
                if is_subject_totals:
                    st.dataframe(totals_frame, use_container_width=True, height=430, hide_index=True)
                    st.download_button("下载主体总额 CSV", totals_frame.to_csv(index=False).encode("utf-8-sig"), "subject_total_results.csv", "text/csv")
                else:
                    st.dataframe(time_df, use_container_width=True, height=430, hide_index=True)
                    st.download_button("下载时序 CSV", time_df.to_csv(index=False).encode("utf-8-sig"), "time_simulation_results.csv", "text/csv")

with compare_tab:
    base=st.session_state.baseline; cur=st.session_state.time_result
    if not base or not isinstance(cur,pd.DataFrame): st.info("完成一次时序仿真后上传修改版政策并再次运行时序仿真，即可自动生成政策版本对比。",icon="↔️")
    else:
        st.markdown('<div class="section"><span class="step">06</span>政策变化影响对比</div>',unsafe_allow_html=True)
        base_meta = base.get("time_meta", {})
        current_meta = st.session_state.time_meta or {}
        base_scenario = base_meta.get("scenario_fingerprint")
        current_scenario = current_meta.get("scenario_fingerprint")
        if base_scenario and current_scenario:
            if base_scenario == current_scenario:
                st.success(f"两次仿真使用相同输入场景：{base_scenario}")
            else:
                st.warning(f"两次仿真的输入场景不同：基准 {base_scenario}，当前 {current_scenario}。请统一时间轴、随机种子及全部参数后再比较。")
        base_formulas = base.get("formulas", [])
        current_formulas = formula_entries(st.session_state.extraction)
        base_formula_id = base_meta.get("formula_id")
        current_formula_id = current_meta.get("formula_id")
        base_selected_formulas = [item for item in base_formulas if item.get("id") == base_formula_id] or base_formulas
        current_selected_formulas = [item for item in current_formulas if item.get("id") == current_formula_id] or current_formulas
        a,b=st.columns(2, gap="large")
        with a:
            render_policy_formula_panel("基准政策", base.get("file", ""), base_selected_formulas, "compare_base_formula", base.get("formula", ""))
            if base_meta:
                result_prefix = "主体总额结果" if base_meta.get("display_mode") == "subject_totals" else "时序仿真结果"
                st.caption(f"{result_prefix}：{base_meta.get('formula_name', '计算公式')} · {base_meta.get('y_name') or base_meta.get('y', '目标输出')}")
        with b:
            render_policy_formula_panel("当前政策", st.session_state.file, current_selected_formulas, "compare_current_formula", formula_label(st.session_state.extraction))
            if current_meta:
                result_prefix = "主体总额结果" if current_meta.get("display_mode") == "subject_totals" else "时序仿真结果"
                st.caption(f"{result_prefix}：{current_meta.get('formula_name', '计算公式')} · {current_meta.get('y_name') or current_meta.get('y', '目标输出')}")

        old=base["data"]
        subject_total_compare = (
            base_meta.get("display_mode") == "subject_totals"
            and current_meta.get("display_mode") == "subject_totals"
        )
        if subject_total_compare:
            base_totals = base_meta.get("component_totals", {})
            current_totals = current_meta.get("component_totals", {})
            categories = list(dict.fromkeys([*base_totals.keys(), *current_totals.keys()]))
            comparison_rows = []
            for category in categories:
                comparison_rows.extend([
                    {"主体类型/计算模式": category, "政策版本": "基准政策", "执行偏差获利总额": base_totals.get(category, np.nan)},
                    {"主体类型/计算模式": category, "政策版本": "当前政策", "执行偏差获利总额": current_totals.get(category, np.nan)},
                ])
            comparison_frame = pd.DataFrame(comparison_rows)
            if not comparison_frame.empty:
                compare_fig = px.bar(
                    comparison_frame,
                    x="主体类型/计算模式",
                    y="执行偏差获利总额",
                    color="政策版本",
                    barmode="group",
                    text_auto=".4s",
                    template="plotly_white",
                    color_discrete_map={"基准政策": "#8a9a96", "当前政策": "#008c74"},
                )
                compare_fig.update_layout(height=560, title="政策调整前后四类主体（六种计算模式）获利总额对比", xaxis_title="主体类型/计算模式", yaxis_title="执行偏差获利总额", margin=dict(l=20, r=20, t=65, b=20))
                st.plotly_chart(style_chart(compare_fig), use_container_width=True)
                comparison_table = pd.DataFrame({
                    "主体类型/计算模式": categories,
                    "基准政策": [base_totals.get(item, np.nan) for item in categories],
                    "当前政策": [current_totals.get(item, np.nan) for item in categories],
                })
                comparison_table["变化值"] = comparison_table["当前政策"] - comparison_table["基准政策"]
                comparison_table["变化率（%）"] = np.where(
                    comparison_table["基准政策"].notna() & (comparison_table["基准政策"] != 0),
                    comparison_table["变化值"] / comparison_table["基准政策"].abs() * 100,
                    np.nan,
                )
                st.dataframe(comparison_table, use_container_width=True, hide_index=True)
            else:
                st.warning("两次政策均未形成可比较的主体总额结果。")
        old_numeric = list(old.select_dtypes(include=np.number).columns)
        current_numeric = list(cur.select_dtypes(include=np.number).columns)
        old_y = base_meta.get("y") if base_meta.get("y") in old.columns else (old_numeric[-1] if old_numeric else None)
        current_y = current_meta.get("y") if current_meta.get("y") in cur.columns else (current_numeric[-1] if current_numeric else None)
        if not subject_total_compare and "时间" in old.columns and "时间" in cur.columns and old_y and current_y:
            if len(old) != len(cur) or not pd.Series(old["时间"]).reset_index(drop=True).equals(pd.Series(cur["时间"]).reset_index(drop=True)):
                st.warning("两次仿真的时间轴设置不同，曲线仍按各自实际时间展示；建议使用相同的开始日期、时间间隔和时段数量。")

            old_values = pd.to_numeric(old[old_y], errors="coerce")
            current_values = pd.to_numeric(cur[current_y], errors="coerce")
            base_result_name = base_meta.get("y_name") or old_y
            current_result_name = current_meta.get("y_name") or current_y
            fig=go.Figure()
            fig.add_trace(go.Scatter(x=old["时间"], y=old_values, mode="lines+markers", name=f"基准政策 · {base_result_name}", line=dict(color="#8a9a96",width=2.4), marker=dict(size=4)))
            fig.add_trace(go.Scatter(x=cur["时间"], y=current_values, mode="lines+markers", name=f"当前政策 · {current_result_name}", line=dict(color="#008c74",width=3), marker=dict(size=4)))
            y_axis_title = base_result_name if base_result_name == current_result_name else "时序仿真结果"
            fig.update_layout(template="plotly_white",height=560,title="政策调整前后时序仿真结果对比",xaxis_title="时间",yaxis_title=y_axis_title,hovermode="x unified",margin=dict(l=20,r=20,t=65,b=20))
            st.plotly_chart(style_chart(fig),use_container_width=True)

            base_mean = old_values.mean()
            current_mean = current_values.mean()
            mean_change = current_mean - base_mean
            mean_change_rate = mean_change / abs(base_mean) * 100 if pd.notna(base_mean) and base_mean != 0 else np.nan
            metric_columns = st.columns(4)
            metric_columns[0].metric("基准均值", f"{base_mean:,.4f}")
            metric_columns[1].metric("当前均值", f"{current_mean:,.4f}")
            metric_columns[2].metric("均值变化", f"{mean_change:+,.4f}")
            metric_columns[3].metric("变化率", f"{mean_change_rate:+.2f}%" if pd.notna(mean_change_rate) else "—")
        elif not subject_total_compare:
            st.warning("两次时序仿真必须都包含时间列和数值型目标输出，才能生成结果曲线对比。")
