"""Shared visual language for the Streamlit application."""
from __future__ import annotations

import json
from html import escape

import streamlit as st

from .config import METRICS_PATH

INK = "#1C1D20"
MUTED = "#6E6B65"
PAPER = "#F6F3ED"
RULE = "#D9D3C7"
COBALT = "#2346C4"
STONE = "#8C877D"

MODEL_COLORS = {"cnn": COBALT, "svm": STONE}

CSS = f"""
<style>
:root {{
  --ink:{INK}; --muted:{MUTED}; --paper:{PAPER}; --rule:{RULE}; --cobalt:{COBALT};
  --serif:"Newsreader", Georgia, serif; --sans:"Inter", system-ui, sans-serif;
  --mono:"IBM Plex Mono", ui-monospace, monospace;
  --ease:cubic-bezier(.22,.61,.36,1);
}}
[data-testid="stMainBlockContainer"] {{ max-width: 1120px; padding-top: 4.2rem; padding-bottom: 3rem; }}
[data-testid="stHeader"] {{ background: rgba(246,243,237,.92); backdrop-filter: blur(6px);
  border-bottom: 1px solid var(--rule); }}
h1, h2, h3 {{ letter-spacing: -0.01em; }}
p, li {{ line-height: 1.65; }}

@keyframes gv-rise {{ from {{ opacity:0; transform: translateY(10px); }} to {{ opacity:1; transform:none; }} }}
@keyframes gv-grow {{ from {{ transform: scaleX(0); }} to {{ transform: scaleX(1); }} }}
@keyframes gv-fade {{ from {{ opacity:0; }} to {{ opacity:1; }} }}
.gv-rise {{ animation: gv-rise .7s var(--ease) both; }}
.gv-d1 {{ animation-delay:.06s; }} .gv-d2 {{ animation-delay:.12s; }} .gv-d3 {{ animation-delay:.18s; }}
[data-testid="stImage"], [data-testid="stVegaLiteChart"], [data-testid="stDataFrame"] {{
  animation: gv-fade .6s var(--ease) both; }}

.gv-eyebrow {{ font-family: var(--mono); font-size: .72rem; letter-spacing: .14em; text-transform: uppercase;
  color: var(--muted); margin: 0 0 .9rem 0; }}
.gv-eyebrow b {{ color: var(--cobalt); font-weight: 500; }}

.gv-hero {{ background: var(--ink); color: #F3EFE7; padding: 3.2rem 3rem 2.8rem; border-radius: 3px;
  margin-bottom: 2.6rem; }}
.gv-hero .gv-eyebrow {{ color: #A9A49A; }}
.gv-hero .gv-eyebrow b {{ color: #8FA6F2; }}
.gv-hero h1 {{ font-family: var(--serif); font-weight: 400; font-size: clamp(2.1rem, 4.4vw, 3.4rem);
  line-height: 1.08; color: #F6F3ED; margin: 0 0 1.2rem 0; padding: 0; max-width: 18ch; }}
.gv-hero p {{ color: #CFCAC0; font-size: 1.06rem; max-width: 60ch; margin: 0; }}

.gv-title {{ font-family: var(--serif); font-weight: 400; font-size: clamp(2rem, 3.6vw, 2.8rem);
  line-height: 1.1; margin: 0 0 .8rem 0; color: var(--ink); }}
.gv-lead {{ font-size: 1.08rem; color: #45464B; max-width: 64ch; margin-bottom: 2.2rem; }}

.gv-section {{ border-top: 1px solid var(--ink); padding-top: 1rem; margin: 2.8rem 0 1.2rem; }}
.gv-section h2 {{ font-family: var(--serif); font-weight: 400; font-size: 1.7rem; margin: .2rem 0 0; padding: 0; }}

.gv-stats {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  border-top: 1px solid var(--rule); border-bottom: 1px solid var(--rule); margin: .4rem 0 1.4rem; }}
.gv-stat {{ padding: 1.1rem 1.2rem 1rem 0; }}
.gv-stat + .gv-stat {{ border-left: 1px solid var(--rule); padding-left: 1.2rem; }}
.gv-stat .v {{ font-family: var(--serif); font-size: 2.3rem; line-height: 1; color: var(--ink); }}
.gv-stat .v.accent {{ color: var(--cobalt); }}
.gv-stat .k {{ font-family: var(--mono); font-size: .7rem; letter-spacing: .1em; text-transform: uppercase;
  color: var(--muted); margin-top: .5rem; }}

.gv-steps {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(200px,1fr)); gap: 0; }}
.gv-step {{ padding: 1rem 1.2rem 1rem 0; border-top: 1px solid var(--rule); }}
.gv-step .n {{ font-family: var(--mono); color: var(--cobalt); font-size: .75rem; }}
.gv-step h4 {{ font-family: var(--serif); font-weight: 400; font-size: 1.2rem; margin: .3rem 0 .35rem; padding:0; }}
.gv-step p {{ font-size: .92rem; color: #4A4B50; margin: 0; }}

.gv-note {{ border-left: 2px solid var(--cobalt); background: #EEF0F6; padding: .85rem 1.1rem;
  font-size: .92rem; color: #2B2D33; margin: 1rem 0 1.4rem; }}
.gv-note b {{ font-weight: 600; }}

.gv-table {{ width: 100%; border-collapse: collapse; font-size: .93rem; margin: .4rem 0 1rem; }}
.gv-table th {{ font-family: var(--mono); font-weight: 400; font-size: .7rem; letter-spacing: .1em;
  text-transform: uppercase; color: var(--muted); text-align: left; padding: .55rem .6rem .55rem 0;
  border-bottom: 1px solid var(--ink); }}
.gv-table td {{ padding: .6rem .6rem .6rem 0; border-bottom: 1px solid var(--rule); vertical-align: top; }}
.gv-table td.num, .gv-table th.num {{ text-align: right; font-family: var(--mono); font-variant-numeric: tabular-nums; }}
.gv-table tr.best td.num {{ color: var(--cobalt); }}

.gv-pred {{ border-top: 1px solid var(--ink); padding-top: .9rem; margin-bottom: 1.4rem; }}
.gv-pred .model {{ font-family: var(--mono); font-size: .72rem; letter-spacing: .12em; text-transform: uppercase;
  color: var(--muted); }}
.gv-pred .label {{ font-family: var(--serif); font-size: 2rem; line-height: 1.15; margin: .3rem 0 .2rem; }}
.gv-pred .meta {{ font-size: .88rem; color: var(--muted); }}
.gv-bars {{ margin-top: .9rem; }}
.gv-bar {{ display: grid; grid-template-columns: 11.5rem 1fr 3.6rem; align-items: center; gap: .7rem;
  font-size: .86rem; padding: .22rem 0; }}
.gv-bar .track {{ height: 6px; background: #E5E0D6; position: relative; overflow: hidden; }}
.gv-bar .fill {{ position:absolute; inset:0 auto 0 0; background: var(--stone, #8C877D); transform-origin: left;
  animation: gv-grow .9s var(--ease) both; }}
.gv-bar.top .fill {{ background: var(--cobalt); }}
.gv-bar.top {{ font-weight: 500; }}
.gv-bar .val {{ font-family: var(--mono); font-size: .78rem; text-align: right; color: #3A3B40; }}

[data-testid="stPageLink"] a {{ border-bottom: 1px solid var(--rule); border-radius: 0; padding: .6rem 0; }}
[data-testid="stPageLink"] a p, [data-testid="stPageLink"] a span {{ color: var(--cobalt) !important; font-weight: 500; }}
[data-testid="stPageLink"] a:hover {{ background: transparent; border-bottom-color: var(--cobalt); }}

.gv-footer {{ margin-top: 4rem; border-top: 1px solid var(--rule); padding-top: 1rem; font-size: .8rem;
  color: var(--muted); display:flex; justify-content: space-between; flex-wrap: wrap; gap: .6rem; }}
.gv-footer span {{ font-family: var(--mono); letter-spacing: .04em; }}

@media (max-width: 640px) {{
  .gv-hero {{ padding: 2.2rem 1.4rem 2rem; }}
  .gv-stat + .gv-stat {{ border-left: none; padding-left: 0; }}
  .gv-bar {{ grid-template-columns: 8.5rem 1fr 3.2rem; }}
}}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def html(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def eyebrow(text: str, num: str | None = None) -> str:
    prefix = f"<b>{escape(num)}</b>&nbsp;&nbsp;" if num else ""
    return f'<div class="gv-eyebrow">{prefix}{escape(text)}</div>'


def page_header(num: str, label: str, title: str, lead: str) -> None:
    html(f'<div class="gv-rise">{eyebrow(label, num)}<h1 class="gv-title">{escape(title)}</h1>'
         f'<p class="gv-lead">{lead}</p></div>')


def section(num: str, title: str) -> None:
    html(f'<div class="gv-section gv-rise">{eyebrow("Section", num)}<h2>{escape(title)}</h2></div>')


def stats(items: list[tuple[str, str, bool]]) -> None:
    cells = "".join(
        f'<div class="gv-stat"><div class="v{" accent" if acc else ""}">{escape(v)}</div>'
        f'<div class="k">{escape(k)}</div></div>' for v, k, acc in items
    )
    html(f'<div class="gv-stats gv-rise gv-d1">{cells}</div>')


def note(markup: str) -> None:
    html(f'<div class="gv-note">{markup}</div>')


def table(headers: list[str], rows: list[list[str]], numeric: set[int] = frozenset(),
          best_row: int | None = None) -> None:
    th = "".join(f'<th class="{"num" if i in numeric else ""}">{escape(h)}</th>' for i, h in enumerate(headers))
    body = ""
    for r, row in enumerate(rows):
        tds = "".join(f'<td class="{"num" if i in numeric else ""}">{c}</td>' for i, c in enumerate(row))
        body += f'<tr class="{"best" if r == best_row else ""}">{tds}</tr>'
    html(f'<table class="gv-table"><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>')


def bars(items: list[tuple[str, float, str]], top_index: int = 0) -> str:
    """items: (label, fraction 0..1 for bar width, formatted value)."""
    out = []
    for i, (label, frac, val) in enumerate(items):
        frac = max(0.0, min(1.0, frac))
        out.append(
            f'<div class="gv-bar{" top" if i == top_index else ""}"><div>{escape(label)}</div>'
            f'<div class="track"><div class="fill" style="width:{frac * 100:.1f}%;animation-delay:{0.05 * i:.2f}s">'
            f'</div></div><div class="val">{escape(val)}</div></div>'
        )
    return f'<div class="gv-bars">{"".join(out)}</div>'


def footer() -> None:
    html('<div class="gv-footer"><div>GastroVision AI · research prototype for education. '
         'Outputs are research classifications, not medical diagnoses.</div>'
         '<span>Kvasir v2 · HOG + Linear SVM · MobileNetV2</span></div>')


@st.cache_data
def load_metrics() -> dict | None:
    if not METRICS_PATH.exists():
        return None
    return json.loads(METRICS_PATH.read_text())


def pct(x: float, digits: int = 1) -> str:
    return f"{x * 100:.{digits}f}%"
