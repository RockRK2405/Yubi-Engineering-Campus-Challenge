"""Report generation: results.json, summary.md and a self-contained dashboard.html.

The dashboard has no external dependencies (works offline / in CI artefacts):
charts are drawn client-side as SVG from embedded JSON, with crosshair
tooltips, legends + direct end labels, light/dark themes and a table view for
every chart-backed number.
"""

from __future__ import annotations

import html
import json
import math
from pathlib import Path

PALETTE_ORDER = ("adaptive", "glft_plain", "fixed_spread", "avellaneda_stoikov", "penny_jumper",
                 "adaptive_no_meta", "adaptive_no_tox")
LABELS = {
    "adaptive": "Adaptive (ours)", "glft_plain": "GLFT plain", "fixed_spread": "Fixed spread",
    "avellaneda_stoikov": "Avellaneda-Stoikov", "penny_jumper": "Penny jumper",
    "adaptive_no_meta": "Ours w/o meta", "adaptive_no_tox": "Ours w/o toxicity",
}


def _fmt(x: float, d: int = 0) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    return f"{x:,.{d}f}"


def _label(s: str) -> str:
    return LABELS.get(s, s)


# ------------------------------------------------------------------ markdown
def markdown_summary(data: dict) -> str:
    agg = data["grid"]
    lines = ["# Evaluation summary", "",
             f"Seeds per cell: {data['config']['seeds']} | steps per run: {data['config']['steps']} | "
             f"P&L in ticks*units marked to hidden fundamental (1 tick = $0.01).", ""]
    strategies = agg["strategies"]
    lines.append("| scenario | " + " | ".join(_label(s) for s in strategies) + " |")
    lines.append("|---|" + "---|" * len(strategies))
    for sc in agg["scenarios"]:
        row = agg["table"][sc]
        best = max(row, key=lambda s: row[s]["pnl"]["mean"])
        cells = []
        for s in strategies:
            m = row[s]["pnl"]
            c = f"{_fmt(m['mean'])} ± {_fmt(m['se'])}"
            cells.append(f"**{c}**" if s == best else c)
        lines.append(f"| {sc} | " + " | ".join(cells) + " |")
    lines += ["", "## Overall (rank by mean P&L per scenario)", "",
              "| strategy | avg rank | scenarios won | scenarios profitable | worst scenario mean P&L |",
              "|---|---|---|---|---|"]
    for s in sorted(agg["overall"], key=lambda s: agg["overall"][s]["avg_rank"]):
        o = agg["overall"][s]
        lines.append(f"| {_label(s)} | {o['avg_rank']:.2f} | {o['scenarios_won']} | {o['scenarios_profitable']} | "
                     f"{_fmt(o['worst_scenario_mean_pnl'])} |")
    if "tournament" in data:
        lines += ["", "## Tournament (all agents in one book)", "",
                  "| # | strategy | avg rank | wins | mean P&L | Sharpe | max DD | adverse sel. (ticks/unit) |",
                  "|---|---|---|---|---|---|---|---|"]
        for i, b in enumerate(data["tournament"]["leaderboard"]):
            lines.append(f"| {i + 1} | {_label(b['strategy'])} | {b['avg_rank']:.2f} | {b['wins']}/{b['matches']} | "
                         f"{_fmt(b['pnl']['mean'])} | {b['sharpe']['mean']:.2f} | {_fmt(b['max_drawdown']['mean'])} | "
                         f"{b['adverse_selection']['mean']:.2f} |")
    inv = data.get("invariants", {})
    if inv:
        lines += ["", "## Invariant audit", ""]
        for k, v in inv.items():
            lines.append(f"- **{k}**: {v}")
    if "benchmarks" in data:
        b = data["benchmarks"]
        me, ag = b["matching_engine"], b["agent"]
        lines += ["", "## Performance", "",
                  f"- Matching engine: {me['ops_per_sec']:,.0f} ops/s, latency p50 {me['latency_us']['p50']:.1f} us, "
                  f"p99 {me['latency_us']['p99']:.1f} us",
                  f"- Agent decision latency: p50 {ag['decision_latency_us']['p50']:.1f} us, "
                  f"p99 {ag['decision_latency_us']['p99']:.1f} us, max {ag['decision_latency_us']['max']:.0f} us",
                  f"- Full simulation: {ag['sim_steps_per_sec']:,.0f} steps/s",
                  f"- Environment: {b['environment']}"]
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------- html
_CSS = """
.viz-root{color-scheme:light;--surface-1:#ffffff;--page:#f9f9f9;--text-primary:#191919;--text-secondary:#666666;
--grid:#e7e7e7;--axis:#c2c2c2;--border:rgba(11,11,11,.10);--good:#006c10;--bad:#c4302f;
--series-1:#257de0;--series-2:#f47230;--series-3:#00b894;--series-4:#f2a600;--series-5:#ee7fac;--series-6:#008a17;--series-7:#6a4ce2;
--div-pos:#cce3fd;--div-neg:#fbd5d5;--div-mid:#efefef;--band:rgba(37,125,224,.18)}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;--surface-1:#191919;--page:#0b0b0b;
--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#303030;--axis:#474747;--border:rgba(255,255,255,.10);--good:#53c556;--bad:#eb6263;
--series-1:#338ced;--series-2:#e76624;--series-3:#00a888;--series-4:#d28e05;--series-5:#e24d8b;--series-6:#0aac23;--series-7:#9887ef;
--div-pos:#0f3a6b;--div-neg:#5a1f20;--div-mid:#383838;--band:rgba(51,140,237,.25)}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--surface-1:#191919;--page:#0b0b0b;--text-primary:#efefef;--text-secondary:#9c9c9c;
--grid:#303030;--axis:#474747;--border:rgba(255,255,255,.10);--good:#53c556;--bad:#eb6263;--series-1:#338ced;--series-2:#e76624;
--series-3:#00a888;--series-4:#d28e05;--series-5:#e24d8b;--series-6:#0aac23;--series-7:#9887ef;--div-pos:#0f3a6b;--div-neg:#5a1f20;
--div-mid:#383838;--band:rgba(51,140,237,.25)}
body{margin:0}
.viz-root{background:var(--page);color:var(--text-primary);font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif;
min-height:100vh;padding:28px clamp(12px,4vw,48px);box-sizing:border-box}
h1{font-size:24px;margin:0 0 4px}h2{font-size:17px;margin:0 0 4px}
.sub{color:var(--text-secondary);margin:0 0 16px}
.card{background:var(--surface-1);border:1px solid var(--border);border-radius:12px;padding:18px 20px;margin:0 0 18px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;margin:0 0 18px}
.tile{background:var(--surface-1);border:1px solid var(--border);border-radius:12px;padding:14px 16px}
.tile .v{font-size:28px;font-weight:600}.tile .k{color:var(--text-secondary);font-size:13px}
.legend{display:flex;flex-wrap:wrap;gap:14px;margin:6px 0 4px;color:var(--text-secondary);font-size:13px}
.legend i{display:inline-block;width:12px;height:3px;border-radius:2px;margin-right:6px;vertical-align:middle}
.chart{position:relative}.chart svg{display:block;width:100%;height:auto;overflow:visible}
.tip{position:absolute;pointer-events:none;background:var(--surface-1);border:1px solid var(--border);border-radius:8px;
padding:8px 10px;font-size:12px;box-shadow:0 4px 14px rgba(0,0,0,.12);display:none;white-space:nowrap;z-index:5}
.tip b{font-weight:600}.tip .sw{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:6px}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:13px}
th,td{padding:6px 8px;text-align:right;border-bottom:1px solid var(--grid)}th:first-child,td:first-child{text-align:left}
th{color:var(--text-secondary);font-weight:500}
.scroll{overflow-x:auto}.pos{background:var(--div-pos)}.neg{background:var(--div-neg)}.best{font-weight:700}
.ok{color:var(--good);font-weight:600}.no{color:var(--bad);font-weight:600}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:18px}
.toggle{float:right;font:inherit;font-size:12px;background:var(--surface-1);color:var(--text-primary);border:1px solid var(--border);
border-radius:8px;padding:4px 10px;cursor:pointer}
small{color:var(--text-secondary)}
"""

_JS = r"""
const C=(n)=>getComputedStyle(document.querySelector('.viz-root')).getPropertyValue(n).trim();
function nice(lo,hi,n){const span=hi-lo||1;const step0=span/n;const mag=Math.pow(10,Math.floor(Math.log10(step0)));
const step=[1,2,2.5,5,10].map(m=>m*mag).find(s=>s>=step0);const a=Math.floor(lo/step)*step;const out=[];
for(let v=a;v<=hi+step*1e-9;v+=step)out.push(+v.toFixed(10));return out;}
function fmt(v){if(v===null||v===undefined||isNaN(v))return'–';const a=Math.abs(v);
if(a>=1e6)return(v/1e6).toFixed(2)+'M';if(a>=1e4)return(v/1e3).toFixed(1)+'k';if(a>=100||Number.isInteger(v))return v.toFixed(0);return v.toFixed(2);}
function lineChart(id,cfg){
 const host=document.getElementById(id);const W=host.clientWidth||800,H=cfg.height||260;
 const m={l:58,r:cfg.endLabels?118:16,t:10,b:30};const iw=W-m.l-m.r,ih=H-m.t-m.b;
 const xs=cfg.x;let lo=Infinity,hi=-Infinity;
 const allv=[];cfg.series.forEach(s=>s.values.forEach(v=>{if(v!==null){allv.push(v)}}));
 (cfg.band?[cfg.band.lo,cfg.band.hi]:[]).forEach(a=>a.forEach(v=>{if(v!==null)allv.push(v)}));
 (cfg.refs||[]).forEach(r=>allv.push(r.y));
 allv.forEach(v=>{lo=Math.min(lo,v);hi=Math.max(hi,v)});if(cfg.yMin!==undefined)lo=Math.min(lo,cfg.yMin);if(cfg.yMax!==undefined)hi=Math.max(hi,cfg.yMax);
 const pad=(hi-lo)*0.06||1;lo-=pad;hi+=pad;if(cfg.floor!==undefined)lo=Math.max(lo,cfg.floor);if(cfg.ceil!==undefined)hi=Math.min(hi,cfg.ceil);let ticks=nice(lo,hi,5);if(cfg.floor!==undefined)ticks=ticks.filter(t=>t>=cfg.floor);if(cfg.ceil!==undefined)ticks=ticks.filter(t=>t<=cfg.ceil);lo=Math.min(lo,ticks[0]);hi=Math.max(hi,ticks[ticks.length-1]);
 const X=i=>m.l+iw*(xs[i]-xs[0])/((xs[xs.length-1]-xs[0])||1),Y=v=>m.t+ih*(1-(v-lo)/(hi-lo));
 let svg=`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${cfg.title||''}">`;
 ticks.forEach(t=>{svg+=`<line x1="${m.l}" x2="${W-m.r}" y1="${Y(t)}" y2="${Y(t)}" stroke="${C('--grid')}" stroke-width="1"/>`+
  `<text x="${m.l-8}" y="${Y(t)+4}" text-anchor="end" font-size="11" fill="${C('--text-secondary')}">${fmt(t)}</text>`});
 nice(xs[0],xs[xs.length-1],6).forEach(t=>{if(t<xs[0]||t>xs[xs.length-1])return;const px=m.l+iw*(t-xs[0])/((xs[xs.length-1]-xs[0])||1);
  svg+=`<text x="${px}" y="${H-8}" text-anchor="middle" font-size="11" fill="${C('--text-secondary')}">${fmt(t)}</text>`});
 svg+=`<line x1="${m.l}" x2="${W-m.r}" y1="${m.t+ih}" y2="${m.t+ih}" stroke="${C('--axis')}"/>`;
 if(cfg.xLabel)svg+=`<text x="${W-m.r}" y="${H-8}" text-anchor="end" font-size="11" fill="${C('--text-secondary')}" dy="-14">${cfg.xLabel}</text>`;
 if(cfg.band){let d='';const b=cfg.band;const idx=xs.map((_,i)=>i).filter(i=>b.lo[i]!==null&&b.hi[i]!==null);
  let seg=[];const segs=[];idx.forEach((i,k)=>{if(k&&i!==idx[k-1]+1){segs.push(seg);seg=[]}seg.push(i)});if(seg.length)segs.push(seg);
  segs.forEach(sg=>{d+='M'+sg.map(i=>`${X(i)},${Y(b.hi[i])}`).join('L')+'L'+sg.slice().reverse().map(i=>`${X(i)},${Y(b.lo[i])}`).join('L')+'Z'});
  svg+=`<path d="${d}" fill="${C('--band')}" stroke="none"/>`;}
 (cfg.refs||[]).forEach(r=>{svg+=`<line x1="${m.l}" x2="${W-m.r}" y1="${Y(r.y)}" y2="${Y(r.y)}" stroke="${C('--text-secondary')}" stroke-dasharray="4 4"/>`+
  `<text x="${m.l+6}" y="${Y(r.y)-5}" font-size="11" fill="${C('--text-secondary')}">${r.label}</text>`});
 cfg.series.forEach(s=>{let d='',pen=false;s.values.forEach((v,i)=>{if(v===null){pen=false;return}d+=(pen?'L':'M')+X(i)+','+Y(v);pen=true});
  svg+=`<path d="${d}" fill="none" stroke="${C(s.color)}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" ${s.dash?'stroke-dasharray="5 4"':''}/>`});
 if(cfg.endLabels){const ends=cfg.series.map(s=>{let i=s.values.length-1;while(i>0&&s.values[i]===null)i--;return{s,y:Y(s.values[i]),v:s.values[i]}})
  .sort((a,b)=>a.y-b.y);for(let k=1;k<ends.length;k++)if(ends[k].y-ends[k-1].y<14)ends[k].y=ends[k-1].y+14;
  ends.forEach(e=>{svg+=`<circle cx="${W-m.r}" cy="${Y(e.v)}" r="4" fill="${C(e.s.color)}" stroke="${C('--surface-1')}" stroke-width="2"/>`+
   `<text x="${W-m.r+8}" y="${e.y+4}" font-size="11" fill="${C('--text-primary')}">${e.s.name}</text>`});}
 svg+=`<line class="xh" x1="0" x2="0" y1="${m.t}" y2="${m.t+ih}" stroke="${C('--axis')}" visibility="hidden"/>`;
 svg+=`<rect x="${m.l}" y="${m.t}" width="${iw}" height="${ih}" fill="transparent" class="hit"/></svg>`;
 host.innerHTML=svg+'<div class="tip"></div>';
 const tip=host.querySelector('.tip'),xh=host.querySelector('.xh'),hit=host.querySelector('.hit'),sv=host.querySelector('svg');
 hit.addEventListener('mousemove',ev=>{const r=sv.getBoundingClientRect();const px=(ev.clientX-r.left)*W/r.width;
  let i=Math.round((px-m.l)/iw*(xs.length-1));i=Math.max(0,Math.min(xs.length-1,i));xh.setAttribute('x1',X(i));xh.setAttribute('x2',X(i));
  xh.setAttribute('visibility','visible');let h=`<b>${cfg.xLabel||'x'} ${fmt(xs[i])}</b><br>`;
  cfg.series.forEach(s=>{h+=`<span class="sw" style="background:${C(s.color)}"></span>${s.name}: <b>${fmt(s.values[i])}</b><br>`});
  if(cfg.band)h+=`<span class="sw" style="background:${C('--band')}"></span>${cfg.band.name}: <b>${fmt(cfg.band.lo[i])} – ${fmt(cfg.band.hi[i])}</b>`;
  tip.innerHTML=h;tip.style.display='block';const left=(X(i)*r.width/W);tip.style.left=Math.min(left+12,r.width-tip.offsetWidth-4)+'px';tip.style.top='8px';});
 hit.addEventListener('mouseleave',()=>{tip.style.display='none';xh.setAttribute('visibility','hidden')});
}
function legend(id,series){document.getElementById(id).innerHTML=series.map(s=>`<span><i style="background:${C(s.color)}"></i>${s.name}</span>`).join('');}
function renderAll(){const D=window.__DATA__;
 if(D.tour){legend('tour-legend',D.tour.series);lineChart('tour-chart',{x:D.tour.x,series:D.tour.series,height:300,endLabels:true,xLabel:'step',title:'Tournament equity'});}
 if(D.anat){const A=D.anat;legend('anat-legend',[{name:'Hidden fundamental',color:'--text-secondary'},{name:'Agent quotes (bid–ask band)',color:'--series-1'}]);
  lineChart('anat-price',{x:A.x,series:[{name:'Fundamental',color:'--text-secondary',values:A.value,dash:true}],band:{name:'Our bid–ask',lo:A.bid,hi:A.ask},height:240,xLabel:'step',title:'Price'});
  lineChart('anat-inv',{x:A.x,series:[{name:'Inventory',color:'--series-1',values:A.position}],refs:[{y:A.limit,label:'+limit'},{y:-A.limit,label:'−limit'}],height:170,xLabel:'step',title:'Inventory'});
  lineChart('anat-tox',{x:A.x,series:[{name:'Toxicity score',color:'--series-1',values:A.tox}],yMin:0,yMax:1,floor:0,ceil:1,height:150,xLabel:'step',title:'Toxicity'});}
}
document.getElementById('theme').addEventListener('click',()=>{const r=document.documentElement;
 r.dataset.theme=(r.dataset.theme==='dark'||(!r.dataset.theme&&matchMedia('(prefers-color-scheme: dark)').matches))?'light':'dark';renderAll();});
window.addEventListener('resize',renderAll);renderAll();
"""

_SERIES_VAR = {s: f"--series-{i + 1}" for i, s in enumerate(PALETTE_ORDER)}


def _downsample(xs: list, n: int = 600) -> list:
    if len(xs) <= n:
        return list(xs)
    step = len(xs) / n
    return [xs[int(i * step)] for i in range(n)]


def _cell_class(v: float) -> str:
    return "pos" if v > 0 else "neg" if v < 0 else ""


def dashboard_html(data: dict) -> str:
    agg = data["grid"]
    esc = html.escape
    strategies = agg["strategies"]
    ref = agg["reference"]
    ov = agg["overall"]
    inv = data.get("invariants", {})

    # ---- chart data
    js_data: dict = {}
    tour = data.get("tournament")
    if tour and tour.get("showcase_curves"):
        curves = tour["showcase_curves"]
        names = [s for s in PALETTE_ORDER if s in curves]
        n = len(next(iter(curves.values())))
        step = max(1, data["config"]["steps"] // 300)
        js_data["tour"] = {"x": [i * step for i in range(n)],
                           "series": [{"name": _label(s), "color": _SERIES_VAR[s], "values": curves[s]} for s in names]}
    anat = data.get("anatomy")
    if anat:
        js_data["anat"] = anat

    # ---- tiles
    tiles = []
    if ref in ov:
        tiles.append((f"{ov[ref]['avg_rank']:.2f}", f"avg rank of {_label(ref)} across {len(agg['scenarios'])} scenarios "
                      f"(1 = best of {len(strategies)})"))
        tiles.append((f"{ov[ref]['scenarios_won']}/{len(agg['scenarios'])}", "scenarios with highest mean P&L"))
    if tour:
        lb = tour["leaderboard"]
        me = next((i for i, b in enumerate(lb) if b["strategy"] == ref), None)
        if me is not None:
            tiles.append((f"#{me + 1}", f"tournament place ({lb[me]['wins']}/{lb[me]['matches']} matches won)"))
    if "benchmarks" in data:
        tiles.append((f"{data['benchmarks']['agent']['decision_latency_us']['p99']:.0f} µs", "agent decision latency p99"))
    if inv:
        tiles.append((str(inv.get("hard_limit_breaches", "–")), "inventory-limit breaches (all runs)"))

    tiles_html = "".join(f'<div class="tile"><div class="v">{esc(v)}</div><div class="k">{esc(k)}</div></div>'
                         for v, k in tiles)

    # ---- scenario table
    head = "".join(f"<th>{esc(_label(s))}</th>" for s in strategies)
    rows = []
    for sc in agg["scenarios"]:
        row = agg["table"][sc]
        best = max(row, key=lambda s: row[s]["pnl"]["mean"])
        cells = []
        for s in strategies:
            p = row[s]["pnl"]
            cls = _cell_class(p["mean"]) + (" best" if s == best else "")
            cells.append(f'<td class="{cls}" title="95% CI [{_fmt(p["ci95"][0])}, {_fmt(p["ci95"][1])}]">'
                         f'{_fmt(p["mean"])}<br><small>± {_fmt(p["se"])}</small></td>')
        rows.append(f"<tr><td>{esc(sc)}</td>{''.join(cells)}</tr>")
    scen_table = f'<div class="scroll"><table><tr><th>scenario</th>{head}</tr>{"".join(rows)}</table></div>'

    # ---- paired comparisons
    comp_rows = []
    for sc in agg["scenarios"]:
        cs = agg["comparisons"].get(sc, {})
        cells = []
        for s in strategies:
            if s == ref:
                continue
            c = cs.get(s)
            if not c:
                cells.append("<td>–</td>")
                continue
            mark = '<span class="ok">✓ sig.</span>' if (c["significant_95"] and c["mean_diff"] > 0) else (
                '<span class="no">✗ sig.</span>' if c["significant_95"] else "<small>n.s.</small>")
            cells.append(f'<td class="{_cell_class(c["mean_diff"])}">{_fmt(c["mean_diff"])}<br>'
                         f'<small>{c["wins"]}/{c["n"]} wins</small> {mark}</td>')
        comp_rows.append(f"<tr><td>{esc(sc)}</td>{''.join(cells)}</tr>")
    comp_head = "".join(f"<th>vs {esc(_label(s))}</th>" for s in strategies if s != ref)
    comp_table = f'<div class="scroll"><table><tr><th>scenario</th>{comp_head}</tr>{"".join(comp_rows)}</table></div>'

    # ---- overall
    ov_rows = "".join(
        f"<tr><td>{esc(_label(s))}</td><td>{ov[s]['avg_rank']:.2f}</td><td>{ov[s]['scenarios_won']}</td>"
        f"<td>{ov[s]['scenarios_profitable']}</td><td>{_fmt(ov[s]['worst_scenario_mean_pnl'])}</td></tr>"
        for s in sorted(ov, key=lambda s: ov[s]["avg_rank"]))
    ov_table = ("<table><tr><th>strategy</th><th>avg rank</th><th>scenarios won</th><th>scenarios profitable</th>"
                f"<th>worst scenario mean P&L</th></tr>{ov_rows}</table>")

    # ---- tournament leaderboard
    tour_html = ""
    if tour:
        lb_rows = "".join(
            f"<tr><td>{i + 1}. {esc(_label(b['strategy']))}</td><td>{b['avg_rank']:.2f}</td><td>{b['wins']}/{b['matches']}</td>"
            f"<td class='{_cell_class(b['pnl']['mean'])}'>{_fmt(b['pnl']['mean'])} <small>± {_fmt(b['pnl']['se'])}</small></td>"
            f"<td>{b['sharpe']['mean']:.2f}</td><td>{_fmt(b['max_drawdown']['mean'])}</td><td>{_fmt(b['volume']['mean'])}</td>"
            f"<td>{b['adverse_selection']['mean']:.2f}</td><td>{b['max_abs_inventory']}</td></tr>"
            for i, b in enumerate(tour["leaderboard"]))
        sc = tour.get("showcase") or {}
        tour_html = f"""
<div class="card"><h2>Tournament: all agents trading in one book</h2>
<p class="sub">Every agent quotes simultaneously against shared adversarial flow plus a public-data HFT predator.
Scenarios: {esc(', '.join(data['config']['tournament_scenarios']))}; {len(data['config']['tournament_seeds'])} seeds each.
Chart: equity (ticks·units, marked to hidden fundamental) in the showcase match ({esc(str(sc.get('scenario')))}, seed {sc.get('seed')}).</p>
<div class="legend" id="tour-legend"></div><div class="chart" id="tour-chart"></div>
<div class="scroll" style="margin-top:12px"><table><tr><th>strategy</th><th>avg rank</th><th>wins</th><th>mean P&L</th><th>Sharpe</th>
<th>max DD</th><th>volume</th><th>adverse sel. (ticks/unit)</th><th>max |inv|</th></tr>{lb_rows}</table></div></div>"""

    anat_html = ""
    if anat:
        anat_html = f"""
<div class="card"><h2>Agent anatomy: {esc(anat['scenario'])} (seed {anat['seed']})</h2>
<p class="sub">How the agent reacts when the hidden value crashes: the quote band (shaded, a few ticks wide) widens or disappears
(circuit breaker / toxicity), inventory stays inside the hard limit, and the toxicity score spikes around the crash
and then decays back once flow normalises. Same x-axis for all three panels.</p>
<div class="legend" id="anat-legend"></div>
<div class="chart" id="anat-price"></div><h2 style="margin-top:10px">Inventory (units)</h2><div class="chart" id="anat-inv"></div>
<h2 style="margin-top:10px">Toxicity score (0–1)</h2><div class="chart" id="anat-tox"></div>
<p class="sub" style="margin-top:8px">P&L {_fmt(anat['pnl'])} · profile usage {esc(json.dumps(anat['profile_usage']))} ·
kill-switch events {anat['kills']}</p></div>"""

    inv_html = ""
    if inv:
        inv_rows = "".join(f"<tr><td>{esc(k.replace('_', ' '))}</td><td>{esc(str(v))}</td></tr>" for k, v in inv.items())
        inv_html = f'<div class="card"><h2>Invariant audit</h2><p class="sub">Checked over every evaluation run.</p><table>{inv_rows}</table></div>'

    bench_html = ""
    if "benchmarks" in data:
        b = data["benchmarks"]
        me, ag = b["matching_engine"], b["agent"]
        lat_rows = "".join(f"<tr><td>{k}</td><td>{me['latency_us'][k]:.2f}</td><td>{ag['decision_latency_us'][k]:.2f}</td></tr>"
                           for k in me["latency_us"])
        bench_html = f"""<div class="card"><h2>Latency & throughput</h2>
<p class="sub">Matching engine {me['ops_per_sec']:,.0f} ops/s · full adversarial simulation {ag['sim_steps_per_sec']:,.0f} steps/s ·
{esc(json.dumps(b['environment']))}</p>
<table><tr><th>percentile (µs)</th><th>matching-engine op</th><th>agent decision</th></tr>{lat_rows}</table></div>"""

    cfg = data["config"]
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Adversarial Market-Making Agent: Evaluation</title><style>{_CSS}</style></head>
<body><div class="viz-root">
<button class="toggle" id="theme">Toggle theme</button>
<h1>Adversarial Market-Making Agent: Evaluation Dashboard</h1>
<p class="sub">{len(agg['scenarios'])} scenarios (named + randomised out-of-sample) × {len(strategies)} strategies × {cfg['seeds']} seeds,
{cfg['steps']} steps each · P&L in ticks·units marked to the hidden fundamental (1 tick = $0.01) · paired by seed (common random numbers).</p>
<div class="tiles">{tiles_html}</div>
{tour_html}
{anat_html}
<div class="card"><h2>Mean P&L by scenario (solo runs)</h2><p class="sub">Mean ± standard error across seeds; bold = best in row;
blue tint = profitable, red tint = losing. Hover a cell for its 95% CI.</p>{scen_table}</div>
<div class="grid2"><div class="card"><h2>Overall ranking</h2>{ov_table}</div>{inv_html}</div>
<div class="card"><h2>Paired comparison: {esc(_label(ref))} minus baseline</h2><p class="sub">Per-seed paired difference in P&L;
"sig." = paired t-test significant at 95%.</p>{comp_table}</div>
{bench_html}
<p class="sub">Generated by <code>mmagent run</code>. Raw data: results.json.</p>
</div><script>window.__DATA__={json.dumps(js_data)};</script><script>{_JS}</script></body></html>"""


def write_reports(data: dict, out_dir: str | Path) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {"json": out / "results.json", "md": out / "summary.md", "html": out / "dashboard.html"}
    paths["json"].write_text(json.dumps(data, indent=1, default=str))
    paths["md"].write_text(markdown_summary(data))
    paths["html"].write_text(dashboard_html(data))
    return paths


def anatomy_payload(res, name: str, telemetry: dict, limit: int, pnl: float, diag: dict) -> dict:
    from ..market.simulator import NO_PRICE

    tr = res.agents[name]
    idx = _downsample(list(range(res.steps)), 600)
    tel_t = {t: i for i, t in enumerate(telemetry["t"])}
    return {
        "scenario": res.scenario, "seed": res.seed,
        "x": [i + 1 for i in idx],
        "value": [round(float(res.value[i]), 2) for i in idx],
        "bid": [None if tr.bid[i] == NO_PRICE else tr.bid[i] for i in idx],
        "ask": [None if tr.ask[i] == NO_PRICE else tr.ask[i] for i in idx],
        "position": [tr.position[i] for i in idx],
        "tox": [telemetry["tox"][tel_t[i + 1]] if (i + 1) in tel_t else None for i in idx],
        "limit": limit, "pnl": pnl, "profile_usage": diag.get("profile_usage", {}),
        "kills": diag.get("kill_switch_events", 0),
    }
