"""Presentation helpers for app.py: theme, page header, hero, readouts, tables, Plotly template, 3D views.

Only HTML/CSS/WebGL and chart styling live here; no analysis.
"""
from __future__ import annotations

import base64
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
import streamlit.components.v1 as components

CSS_FILE = Path(__file__).parent / "assets" / "style.css"

# Deep-space palette. One meaning per colour, in text and charts: orbit = observed altitude, burn = reboosts,
# fit = fitted classical models, lilac = Prophet / AutoTS / advanced, alert = counterfactuals and warnings.
PAPER, SURFACE, INK, MUTED, RULE = "#04060D", "#0C1326", "#E4ECFF", "#8F9DBC", "rgba(126,160,255,0.22)"
ORBIT, BURN, FIT, LILAC, ALERT, SAND = "#5EA8FF", "#FF8A3D", "#3DDC97", "#A78BFA", "#FF5C7A", "#55658A"
TEXT = INK
FONT = "'IBM Plex Sans', system-ui, -apple-system, 'Segoe UI', sans-serif"
DISPLAY = "'Space Grotesk', 'IBM Plex Sans', system-ui, sans-serif"
MONO = "'JetBrains Mono', ui-monospace, Menlo, monospace"
ORBIT_BAND = "rgba(94,168,255,0.16)"
CLEAR = "rgba(0,0,0,0)"
GRID = "rgba(126,160,255,0.10)"
# altitude colour ramp for 3D views: low = deep violet, high = ice blue
SPACE_SCALE = [[0.0, "#3B1E8C"], [0.35, "#2F5BFF"], [0.7, "#5EC8FF"], [1.0, "#E8F7FF"]]
FLUX_SCALE = [[0.0, "#2A0F5C"], [0.4, "#B4307A"], [0.75, "#FF8A3D"], [1.0, "#FFE08A"]]

_axis = dict(automargin=True, gridcolor=GRID, zerolinecolor="rgba(126,160,255,0.22)", linecolor="rgba(126,160,255,0.22)",
             tickcolor="rgba(126,160,255,0.22)", title=dict(font=dict(color=MUTED, size=12)),
             tickfont=dict(color=MUTED, size=11, family=MONO))
_scene_axis = dict(backgroundcolor="rgba(18,30,62,0.35)", showbackground=True, gridcolor="rgba(126,160,255,0.16)",
                   zerolinecolor="rgba(126,160,255,0.25)", linecolor="rgba(126,160,255,0.3)",
                   title=dict(font=dict(color=MUTED, size=12)), tickfont=dict(color=MUTED, size=10, family=MONO))
pio.templates["report"] = go.layout.Template(layout=dict(
    font=dict(family=FONT, color=INK, size=13),
    paper_bgcolor=CLEAR, plot_bgcolor=CLEAR,
    colorway=[ORBIT, BURN, FIT, LILAC, ALERT, SAND],
    title=dict(font=dict(size=15, color=INK, family=DISPLAY), x=0.01, xanchor="left"),
    xaxis=_axis, yaxis=_axis,
    scene=dict(xaxis=_scene_axis, yaxis=_scene_axis, zaxis=_scene_axis, bgcolor=CLEAR),
    legend=dict(orientation="h", y=-0.2, font=dict(color=MUTED, size=12), bgcolor=CLEAR),
    hoverlabel=dict(bgcolor=SURFACE, bordercolor="#2A3D6E", font=dict(family=MONO, color=INK, size=12)),
    margin=dict(l=12, r=12, t=52, b=12),
    polar=dict(bgcolor=CLEAR), coloraxis=dict(colorbar=dict(tickfont=dict(color=MUTED))),
))


def apply_theme() -> None:
    st.markdown(f"<style>{CSS_FILE.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def style(fig: go.Figure, title: str, y: str | None, x: str = "Date (UTC)") -> go.Figure:
    # font and backgrounds must sit on the layout itself: Streamlit fills them in otherwise (template values don't count)
    fig.update_layout(template="report", title=title, xaxis_title=x, yaxis_title=y,
                      font=dict(family=FONT, color=INK, size=13), paper_bgcolor=CLEAR, plot_bgcolor=CLEAR)
    fig.update_yaxes(automargin=True)  # long model names on bar charts would be clipped otherwise
    return fig


def chart(fig: go.Figure, where=st) -> None:
    """Render with our template (Streamlit's own chart theme would override it)."""
    where.plotly_chart(fig, theme=None, config={"displaylogo": False})


_EMBLEM = ('<div class="orb3d" aria-hidden="true"><div class="scene"><div class="ring"><i></i></div>'
           '<div class="ring r2"><i></i></div></div><div class="planet"></div></div>')


def page_header(title: str, lede: str, kicker: str = "ISS · NORAD 25544") -> None:
    st.html(f'<header class="ph"><div><p class="kicker">{escape(kicker)}</p><h1>{escape(title)}</h1>'
            f'<p class="lede">{escape(lede)}</p></div>{_EMBLEM}</header>')


def source_line(name: str, kind: str, simulated: bool, label: str, extra: str = "") -> None:
    if simulated:
        st.html(f'<div class="sim" role="note">{escape(label)}</div>')
    else:
        tail = f": {escape(extra)}" if extra else "."
        st.html(f'<p class="src"><span class="dot"></span>Observed ISS data from {escape(name)}{tail}</p>')


def footer(lines: list[str]) -> None:
    st.html('<footer class="foot">' + "".join(f"<p>{escape(t)}</p>" for t in lines) + "</footer>")


def readouts(items: list[tuple]) -> None:
    """Row of key values. Item: (label, value, unit, note, tone); tone in orbit|burn|alert|fit|lilac|''."""
    cells = []
    for label, value, unit, note, tone in items:
        u = f'<span class="ro-u">{escape(unit)}</span>' if unit else ""
        n = f'<div class="ro-n">{escape(note)}</div>' if note else ""
        cells.append(f'<div class="ro {tone}"><div class="ro-l">{escape(label)}</div>'
                     f'<div class="ro-v">{escape(str(value))}{u}</div>{n}</div>')
    st.html(f'<div class="readouts">{"".join(cells)}</div>')


def _rich(text: str) -> str:
    """Escape, then turn **x** into <b>x</b>."""
    parts = escape(text).split("**")
    return "".join(f"<b>{p}</b>" if i % 2 else p for i, p in enumerate(parts))


def callout(title: str, body: str, tone: str = "orbit") -> None:
    """A highlighted reading of a result (tone: orbit|burn|fit|alert|lilac)."""
    st.html(f'<aside class="callout {tone}"><h4>{escape(title)}</h4><p>{_rich(body)}</p></aside>')


def findings(items: list[str]) -> None:
    """Numbered list of findings; **bold** opens each one."""
    lis = "".join(f"<li>{_rich(t)}</li>" for t in items)
    st.html(f'<ol class="findings">{lis}</ol>')


def table(df: pd.DataFrame, formats: dict | None = None, highlight: int | None = None, numeric: set | None = None,
          caption: str = "") -> None:
    """A clean HTML table. ``formats`` maps column -> format spec or callable; ``highlight`` is a row position."""
    formats = formats or {}
    numeric = numeric if numeric is not None else {c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])}

    def cell(col, v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "–"
        f = formats.get(col)
        if callable(f):
            return f(v)
        if f:
            return format(v, f)
        return f"{v:.3f}" if isinstance(v, float) else str(v)

    head = "".join(f'<th class="{"num" if c in numeric else ""}">{escape(str(c))}</th>' for c in df.columns)
    rows = []
    for i, (_, r) in enumerate(df.iterrows()):
        tds = "".join(f'<td class="{"num" if c in numeric else ""}">{escape(cell(c, r[c]))}</td>' for c in df.columns)
        rows.append(f'<tr class="{"hl" if i == highlight else ""}">{tds}</tr>')
    cap = f"<caption>{escape(caption)}</caption>" if caption else ""
    st.html(f'<div class="tbl"><table>{cap}<thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>')


def sawtooth_svg(alt: pd.Series, events: pd.DataFrame, days: int = 730, w: int = 1000, h: int = 200) -> tuple[str, str]:
    """Static SVG of the last ``days`` of altitude with reboosts marked, for the hero panel, and its text."""
    s = alt[alt.index > alt.index[-1] - pd.Timedelta(days=days)]
    lo, hi = float(s.min()), float(s.max())
    pad_y, right = 16, 58                                   # right margin holds the km labels
    span = max((s.index[-1] - s.index[0]).days, 1)
    rng = max(hi - lo, 1e-6)
    sx = lambda d: (d - s.index[0]).days / span * (w - right)          # noqa: E731
    sy = lambda v: pad_y + (hi - v) / rng * (h - 2 * pad_y)             # noqa: E731
    pts = " L".join(f"{sx(d):.1f},{sy(v):.1f}" for d, v in zip(s.index, s.to_numpy()))
    area = f"M{sx(s.index[0]):.1f},{h} L{pts} L{sx(s.index[-1]):.1f},{h} Z"
    ticks = np.linspace(lo, hi, 3)
    grid = "".join(f'<line x1="0" x2="{w - right + 6}" y1="{sy(t):.1f}" y2="{sy(t):.1f}"/>' for t in ticks)
    labels = "".join(f'<text x="{w - right + 12}" y="{sy(t) + 4:.1f}">{t:.0f} km</text>' for t in ticks)
    ev = events[events["end_date"] >= s.index[0]]
    burns = "".join(f'<path class="burn" d="M{sx(d):.1f},{sy(a) - 8:.1f} l-5,-9 h10 z"/>'
                    for d, a in zip(ev["end_date"], ev["altitude_after_km"]))
    dates = (f'<text x="0" y="{h + 22}">{s.index[0]:%b %Y}</text>'
             f'<text x="{w - right}" y="{h + 22}" text-anchor="end">{s.index[-1]:%d %b %Y}</text>')
    css = ("<style>.g line{stroke:rgba(214,228,255,.12);stroke-dasharray:2 6}"
           "text{fill:#8F9DBC;font:500 12px 'JetBrains Mono',ui-monospace,monospace}"
           ".alt{fill:none;stroke:#A9CDFF;stroke-width:1.8;stroke-linejoin:round;filter:url(#glow)}"
           ".area{fill:url(#fade)}.burn{fill:#FF9A3D;filter:url(#glow)}</style>"
           '<defs><linearGradient id="fade" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#5E9BFF" '
           'stop-opacity=".32"/><stop offset="1" stop-color="#5E9BFF" stop-opacity="0"/></linearGradient>'
           '<filter id="glow" x="-20%" y="-20%" width="140%" height="140%"><feGaussianBlur stdDeviation="2.2" '
           'result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter></defs>')
    desc = (f"ISS daily mean altitude from {s.index[0]:%d %b %Y} to {s.index[-1]:%d %b %Y}, between {lo:.0f} "
            f"and {hi:.0f} km, with {len(ev)} candidate reboosts marked.")
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 -14 {w} {h + 42}">{css}'
           f'<g class="g">{grid}</g><path class="area" d="{area}"/><path class="alt" d="M{pts}"/>'
           f'{labels}{burns}{dates}</svg>')
    return svg, desc


# ------------------------------------------------------------------ 3D globe hero (Three.js, WebGL) ----
_GLOBE_HTML = r"""<!doctype html><html><head><meta charset="utf-8">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=IBM+Plex+Sans:wght@400;500&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">
<style>
html,body{margin:0;height:100%;overflow:hidden;color:#E4ECFF;font-family:'IBM Plex Sans',system-ui,sans-serif;
  background:radial-gradient(900px 500px at 75% 50%,#0B1636 0%,#03050C 60%,#02030A 100%)}
#c{position:absolute;inset:0;width:100%;height:100%;display:block;cursor:grab;touch-action:none}
#c:active{cursor:grabbing}
.ov{position:absolute;left:46px;top:42px;max-width:min(540px,50%);pointer-events:none}
.kick{font:500 11px/1 'JetBrains Mono',monospace;letter-spacing:.26em;color:#5EA8FF;text-transform:uppercase;
  text-shadow:0 0 12px rgba(94,168,255,.8);display:flex;align-items:center;gap:10px}
.kick i{width:7px;height:7px;border-radius:50%;background:#3DDC97;box-shadow:0 0 10px #3DDC97;animation:p 1.8s ease-in-out infinite}
@keyframes p{50%{opacity:.3}}
h1{font:600 clamp(32px,4.6vw,58px)/1.0 'Space Grotesk',sans-serif;letter-spacing:-.035em;margin:18px 0 0;
  background:linear-gradient(180deg,#fff 35%,#9DBBFF);-webkit-background-clip:text;background-clip:text;color:transparent}
.sub{color:#A3B3D3;font-size:clamp(14px,1.35vw,16.5px);line-height:1.6;margin:16px 0 0}
.hud{position:absolute;left:46px;bottom:38px;display:flex;gap:10px;flex-wrap:wrap;pointer-events:none;max-width:60%}
.hud div{padding:10px 14px 9px;border-radius:12px;background:rgba(10,16,36,.55);border:1px solid rgba(126,160,255,.22);
  backdrop-filter:blur(10px);-webkit-backdrop-filter:blur(10px);min-width:92px}
.hud span{display:block;font:500 9.5px 'JetBrains Mono',monospace;letter-spacing:.16em;text-transform:uppercase;color:#8F9DBC}
.hud b{display:block;font:600 19px 'JetBrains Mono',monospace;color:#fff;margin-top:6px;white-space:nowrap}
.hud b small{font:500 11px 'IBM Plex Sans',sans-serif;color:#8F9DBC;margin-left:4px}
.hud .o b{color:#9DCBFF;text-shadow:0 0 14px rgba(94,168,255,.7)}
.hud .b b{color:#FFB27A;text-shadow:0 0 14px rgba(255,138,61,.7)}
.hud .f b{color:#7FF0BE;text-shadow:0 0 14px rgba(61,220,151,.6)}
.hint{position:absolute;right:22px;bottom:16px;font:500 9.5px 'JetBrains Mono',monospace;letter-spacing:.18em;
  color:#55638A;text-transform:uppercase;pointer-events:none}
.tag{position:absolute;left:0;top:0;font:500 11px 'JetBrains Mono',monospace;color:#FFE1C9;pointer-events:none;
  white-space:nowrap;text-shadow:0 0 8px rgba(255,138,61,.9);transition:opacity .3s;padding-left:16px}
.tag:before{content:"";position:absolute;left:0;top:50%;width:11px;height:1px;background:#FFB27A}
.tag.l{padding:0 16px 0 0}.tag.l:before{left:auto;right:0}
.fb{display:none;position:absolute;right:8%;top:50%;width:min(44vw,420px);aspect-ratio:1;transform:translateY(-50%);border-radius:50%;
  background:radial-gradient(circle at 32% 30%,#BFE2FF 0%,#3D7FE0 28%,#163A86 58%,#040B22 100%);
  box-shadow:0 0 80px 10px rgba(94,168,255,.35),inset -40px -50px 90px rgba(0,0,0,.75)}
body.nogl .fb{display:block} body.nogl #c,body.nogl .tag{display:none}
@media(max-width:720px){.ov{max-width:none;right:22px;left:22px;top:26px}.hud{left:22px;bottom:22px;max-width:none}
  .hud div{min-width:0}.hint{display:none}.fb{opacity:.35}}
</style></head><body>
<canvas id="c" role="img" aria-label="Interactive 3D Earth with the ISS orbit drawn to scale at __ALT__ km"></canvas>
<div class="fb"></div>
<div class="ov"><div class="kick"><i></i>Live analysis · NORAD 25544</div><h1>__TITLE__</h1><p class="sub">__SUB__</p></div>
<div class="hud">__HUD__</div>
<div class="tag" id="tag">ISS · __ALT__ km</div>
<div class="hint">Drag to rotate · orbit to scale</div>
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script>
(function () {
  if (!window.THREE) { document.body.classList.add('nogl'); return; }
  var T = THREE, ALT = __ALT__, RE = 6371.0, RO = (RE + ALT) / RE, INC = 51.64 * Math.PI / 180;
  var still = window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches;
  var canvas = document.getElementById('c'), tag = document.getElementById('tag');
  var renderer;
  try { renderer = new T.WebGLRenderer({canvas: canvas, antialias: true, alpha: true}); }
  catch (e) { document.body.classList.add('nogl'); return; }
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  var scene = new T.Scene(), camera = new T.PerspectiveCamera(33, 1, 0.05, 500);
  camera.position.set(0, 0.25, 4.6); camera.lookAt(0, 0, 0);

  // ---- stars, with a denser Milky Way band
  function dotTexture(inner, outer) {
    var c = document.createElement('canvas'); c.width = c.height = 64; var g = c.getContext('2d');
    var r = g.createRadialGradient(32, 32, 0, 32, 32, 32);
    r.addColorStop(0, inner); r.addColorStop(0.25, outer); r.addColorStop(1, 'rgba(0,0,0,0)');
    g.fillStyle = r; g.fillRect(0, 0, 64, 64); return new T.CanvasTexture(c);
  }
  var N = 4200, pos = new Float32Array(N * 3), col = new Float32Array(N * 3), band = new T.Vector3(0.3, 1, 0.2).normalize();
  for (var i = 0; i < N; i++) {
    var v = new T.Vector3(Math.random() * 2 - 1, Math.random() * 2 - 1, Math.random() * 2 - 1).normalize();
    if (i < N * 0.45) { v.addScaledVector(band, -v.dot(band) * (1 - Math.random() * 0.25)).normalize(); }
    v.multiplyScalar(80 + Math.random() * 60); pos.set([v.x, v.y, v.z], i * 3);
    var t = Math.random(), b = 0.55 + Math.random() * 0.45;
    col.set(t < 0.15 ? [b, b * 0.85, b * 0.7] : t < 0.4 ? [b * 0.75, b * 0.85, b] : [b, b, b], i * 3);
  }
  var sg = new T.BufferGeometry(); sg.setAttribute('position', new T.BufferAttribute(pos, 3));
  sg.setAttribute('color', new T.BufferAttribute(col, 3));
  var stars = new T.Points(sg, new T.PointsMaterial({size: 0.55, map: dotTexture('#fff', 'rgba(255,255,255,0.5)'),
    vertexColors: true, transparent: true, depthWrite: false, blending: T.AdditiveBlending}));
  scene.add(stars);

  // ---- rig: drag rotates "ctrl"; "tilt" holds Earth's axial tilt; earth spins inside it
  var ctrl = new T.Group(), tilt = new T.Group(), spin = new T.Group();
  scene.add(ctrl); ctrl.add(tilt); tilt.add(spin); tilt.rotation.z = 23.44 * Math.PI / 180;
  var sun = new T.Vector3(-1.0, 0.35, 0.55).normalize();

  var NOISE = [
    'vec3 h3(vec3 p){p=vec3(dot(p,vec3(127.1,311.7,74.7)),dot(p,vec3(269.5,183.3,246.1)),dot(p,vec3(113.5,271.9,124.6)));',
    'return fract(sin(p)*43758.5453123);}',
    'float nz(vec3 p){vec3 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);',
    'float n000=h3(i).x,n100=h3(i+vec3(1,0,0)).x,n010=h3(i+vec3(0,1,0)).x,n110=h3(i+vec3(1,1,0)).x;',
    'float n001=h3(i+vec3(0,0,1)).x,n101=h3(i+vec3(1,0,1)).x,n011=h3(i+vec3(0,1,1)).x,n111=h3(i+vec3(1,1,1)).x;',
    'return mix(mix(mix(n000,n100,f.x),mix(n010,n110,f.x),f.y),mix(mix(n001,n101,f.x),mix(n011,n111,f.x),f.y),f.z);}',
    'float fbm(vec3 p){float s=0.,a=.5;for(int i=0;i<6;i++){s+=a*nz(p);p=p*2.03+vec3(1.7,9.2,3.1);a*=.5;}return s;}'
  ].join('\n');
  var VS = 'varying vec3 vP;varying vec3 vN;varying vec3 vV;void main(){vP=position;vec4 w=modelMatrix*vec4(position,1.);' +
           'vN=normalize(mat3(modelMatrix)*normal);vV=normalize(cameraPosition-w.xyz);gl_Position=projectionMatrix*viewMatrix*w;}';

  // ---- procedural Earth: oceans, continents, ice caps, specular glint, city lights on the night side
  var earth = new T.Mesh(new T.SphereGeometry(1, 128, 128), new T.ShaderMaterial({
    uniforms: {sun: {value: sun}},
    vertexShader: VS,
    fragmentShader: 'uniform vec3 sun;varying vec3 vP;varying vec3 vN;varying vec3 vV;' + NOISE + [
      'void main(){vec3 p=normalize(vP);',
      'float n=fbm(p*1.7+vec3(3.1,1.2,7.7));float m=fbm(p*7.+vec3(5.));',
      'float land=smoothstep(.555,.575,n);',
      'vec3 ocean=mix(vec3(.004,.03,.11),vec3(.02,.13,.33),smoothstep(.35,.56,n));',
      'float arid=smoothstep(.45,.75,m)*(1.-smoothstep(.0,.5,abs(abs(p.y)-.38)));',
      'vec3 ground=mix(vec3(.06,.17,.07),vec3(.20,.27,.11),smoothstep(.3,.7,m));ground=mix(ground,vec3(.55,.43,.27),arid*.8);',
      'vec3 c=mix(ocean,ground,land);',
      'float ice=smoothstep(.80,.87,abs(p.y)+.06*(m-.5));c=mix(c,vec3(.86,.92,.98),ice);',
      'float d=dot(vN,sun);float day=smoothstep(-.18,.22,d);',
      'vec3 h=normalize(sun+vV);float sp=pow(max(dot(vN,h),0.),90.)*(1.-land)*(1.-ice);',
      'vec3 lit=c*(.04+1.1*max(d,0.))+sp*vec3(1.,.86,.66)*.35;',
      'float city=smoothstep(.60,.72,fbm(p*26.))*land*(1.-ice)*smoothstep(.5,.6,n+.02);',
      'vec3 night=vec3(1.,.66,.32)*city*1.25+c*.025;',
      'vec3 o=mix(night,lit,day);',
      'float fr=pow(1.-max(dot(vN,vV),0.),2.6);o+=vec3(.25,.55,1.)*fr*(.12+.85*day);',
      'gl_FragColor=vec4(o,1.);}'].join('\n')
  }));
  spin.add(earth);

  // ---- drifting cloud deck
  var cloudMat = new T.ShaderMaterial({
    uniforms: {sun: {value: sun}, t: {value: 0}}, transparent: true, depthWrite: false,
    vertexShader: VS,
    fragmentShader: 'uniform vec3 sun;uniform float t;varying vec3 vP;varying vec3 vN;varying vec3 vV;' + NOISE + [
      'void main(){vec3 p=normalize(vP);float f=fbm(p*3.2+vec3(t*.012,0.,t*.006));',
      'float a=smoothstep(.56,.78,f)*.8*(1.-smoothstep(.9,1.,abs(p.y)));',
      'float d=max(dot(vN,sun),0.);gl_FragColor=vec4(vec3(.95)*(.03+1.05*d),a*(.15+.85*smoothstep(-.1,.3,dot(vN,sun))));}'
    ].join('\n')
  });
  var clouds = new T.Mesh(new T.SphereGeometry(1.008, 96, 96), cloudMat); spin.add(clouds);

  // ---- atmosphere halo
  var halo = new T.Mesh(new T.SphereGeometry(1.11, 96, 96), new T.ShaderMaterial({
    uniforms: {sun: {value: sun}}, side: T.BackSide, transparent: true, depthWrite: false, blending: T.AdditiveBlending,
    vertexShader: 'varying vec3 vN;varying vec3 vW;void main(){vN=normalize(normalMatrix*normal);vW=normalize(mat3(modelMatrix)*normal);' +
                  'gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',
    fragmentShader: 'uniform vec3 sun;varying vec3 vN;varying vec3 vW;void main(){float i=pow(max(.66-dot(vN,vec3(0,0,1.)),0.),3.);' +
                    'float s=.25+.75*smoothstep(-.4,.6,dot(vW,sun));gl_FragColor=vec4(vec3(.28,.58,1.)*i*1.5*s,1.);}'
  }));
  tilt.add(halo);

  // ---- ISS orbit plane: 51.6 deg inclination, slowly precessing node
  var plane = new T.Group(); tilt.add(plane); var node = new T.Group(); plane.add(node); node.rotation.x = INC;
  var ring = [];
  for (var k = 0; k <= 256; k++) { var a = k / 256 * Math.PI * 2; ring.push(new T.Vector3(Math.cos(a) * RO, 0, Math.sin(a) * RO)); }
  node.add(new T.Line(new T.BufferGeometry().setFromPoints(ring),
    new T.LineBasicMaterial({color: 0x5EA8FF, transparent: true, opacity: 0.32})));

  var TR = 90, trPos = new Float32Array(TR * 3), trCol = new Float32Array(TR * 3);
  var trail = new T.BufferGeometry(); trail.setAttribute('position', new T.BufferAttribute(trPos, 3));
  trail.setAttribute('color', new T.BufferAttribute(trCol, 3));
  node.add(new T.Line(trail, new T.LineBasicMaterial({vertexColors: true, transparent: true, blending: T.AdditiveBlending})));
  for (var j = 0; j < TR; j++) { var f = Math.pow(1 - j / TR, 1.6); trCol.set([1.0 * f, 0.62 * f, 0.30 * f], j * 3); }

  var iss = new T.Sprite(new T.SpriteMaterial({map: dotTexture('#FFFFFF', 'rgba(255,170,110,0.85)'),
    blending: T.AdditiveBlending, depthWrite: false}));
  iss.scale.set(0.13, 0.13, 1); node.add(iss);
  // a tiny station: truss plus four solar wings, so it reads as hardware when the camera is close
  var hw = new T.Group(), mat = new T.MeshBasicMaterial({color: 0xFFD9B8});
  hw.add(new T.Mesh(new T.BoxGeometry(0.05, 0.004, 0.004), mat));
  var wing = new T.MeshBasicMaterial({color: 0x7FB0FF, side: T.DoubleSide});
  [-0.022, -0.012, 0.012, 0.022].forEach(function (x) { var m = new T.Mesh(new T.PlaneGeometry(0.007, 0.03), wing); m.position.x = x; hw.add(m); });
  node.add(hw);

  // ---- interaction
  var yaw = -0.5, pitch = 0.12, vy = 0, vp = 0, drag = false, lx = 0, ly = 0, idle = 0;
  canvas.addEventListener('pointerdown', function (e) { drag = true; lx = e.clientX; ly = e.clientY; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener('pointermove', function (e) {
    if (!drag) return; vy = (e.clientX - lx) * 0.005; vp = (e.clientY - ly) * 0.004; lx = e.clientX; ly = e.clientY; idle = 0;
  });
  ['pointerup', 'pointercancel', 'pointerleave'].forEach(function (n) { canvas.addEventListener(n, function () { drag = false; }); });

  var W = 0, H = 0;
  function resize() {
    var w = canvas.clientWidth, h = canvas.clientHeight; if (w === W && h === H) return; W = w; H = h;
    renderer.setSize(w, h, false); camera.aspect = w / h;
    var wide = w > 720, half = Math.tan(camera.fov * Math.PI / 360);
    camera.position.z = wide ? 5.4 : 6.4;
    var halfW = camera.position.z * half * (w / h);           // visible half-width at the planet's depth
    ctrl.position.set(wide ? Math.min(halfW - 1.35, 1.6) : 0, wide ? 0.0 : -0.45, 0);
    camera.updateProjectionMatrix();
  }

  var theta = 0, last = performance.now(), tmp = new T.Vector3(), cam = new T.Vector3(), ctr = new T.Vector3();
  function frame(now) {
    resize();
    var dt = Math.min((now - last) / 1000, 0.05); last = now; var sp = still ? 0 : 1;
    yaw += vy; pitch = Math.max(-0.9, Math.min(0.9, pitch + vp)); vy *= 0.92; vp *= 0.92; idle += dt;
    if (!drag && idle > 1.5) yaw += 0.02 * dt * sp;
    ctrl.rotation.set(pitch, yaw, 0);
    spin.rotation.y += 0.045 * dt * sp; cloudMat.uniforms.t.value += dt * sp;
    plane.rotation.y -= 0.004 * dt * sp;
    theta += 0.32 * dt * sp;
    iss.position.set(Math.cos(theta) * RO, 0, Math.sin(theta) * RO);
    hw.position.copy(iss.position); hw.rotation.y = -theta;
    for (var j = 0; j < TR; j++) { var a = theta - j * 0.012; trPos.set([Math.cos(a) * RO, 0, Math.sin(a) * RO], j * 3); }
    trail.attributes.position.needsUpdate = true;
    var pulse = 0.12 + 0.025 * Math.sin(now * 0.004); iss.scale.set(pulse, pulse, 1);

    // label follows the station; hidden while it is behind the planet
    iss.getWorldPosition(tmp); earth.getWorldPosition(ctr); cam.copy(camera.position).sub(ctr).normalize();
    var rel = tmp.clone().sub(ctr), along = rel.dot(cam), perp = rel.clone().sub(cam.clone().multiplyScalar(along)).length();
    var hidden = along < 0 && perp < 1.0;
    var s = tmp.clone().project(camera);
    var px = (s.x * 0.5 + 0.5) * W, flip = px > W - 150;     // near the right edge, put the label on the left
    tag.style.transform = 'translate(' + px + 'px,' + ((-s.y * 0.5 + 0.5) * H - 7) + 'px)' + (flip ? ' translateX(-100%)' : '');
    tag.classList.toggle('l', flip);
    tag.style.opacity = hidden ? 0 : 1;

    renderer.render(scene, camera);
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
})();
</script></body></html>"""


def globe_hero(title: str, subtitle: str, altitude_km: float, hud: list[tuple[str, str, str, str]],
               height: int = 600) -> None:
    """Full-width interactive 3D Earth with the ISS orbit drawn to scale. hud item: (label, value, unit, tone)."""
    cells = "".join(f'<div class="{tone}"><span>{escape(label)}</span><b>{escape(value)}'
                    f'{f"<small>{escape(unit)}</small>" if unit else ""}</b></div>' for label, value, unit, tone in hud)
    html = (_GLOBE_HTML.replace("__TITLE__", escape(title)).replace("__SUB__", escape(subtitle))
            .replace("__HUD__", cells).replace("__ALT__", f"{altitude_km:.1f}"))
    if hasattr(st, "iframe"):                 # Streamlit >= 1.52; components.html is deprecated
        st.iframe(html, height=height)
    else:
        components.html(html, height=height)


def hero(title: str, subtitle: str, trace: tuple[str, str], finding: str, altitude_km: float | None = None,
         hud: list[tuple[str, str, str, str]] | None = None) -> None:
    """Overview hero: the 3D globe, then the headline finding and the recent sawtooth."""
    if altitude_km is not None:
        globe_hero(title, subtitle, altitude_km, hud or [])
    else:
        page_header(title, subtitle)
    svg, desc = trace
    src = "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()
    legend = ('<p class="legend"><span><i class="l-alt"></i>Daily mean altitude, last two years</span>'
              '<span><i class="l-burn"></i>Reboost burn</span></p>')
    st.html(f'<section class="hero-text"><p class="finding">{escape(finding)}</p>'
            f'<figure class="trace"><img src="{src}" alt="{escape(desc)}">{legend}</figure></section>')


def steps(items: list[tuple[str, str]]) -> None:
    lis = "".join(f"<li><b>{escape(t)}</b><span>{escape(d)}</span></li>" for t, d in items)
    st.html(f'<ol class="steps">{lis}</ol>')


# ------------------------------------------------------------------ 3D Plotly views ----
def _scene_layout(fig: go.Figure, title: str, height: int, scene: dict) -> go.Figure:
    fig.update_layout(template="report", title=title, height=height, paper_bgcolor=CLEAR, plot_bgcolor=CLEAR,
                      font=dict(family=FONT, color=INK, size=13), margin=dict(l=0, r=0, t=56, b=0),
                      scene={"bgcolor": CLEAR, **scene}, legend=dict(orientation="h", y=0.02, x=0.01))
    return fig


def sawtooth_3d(alt: pd.Series, events: pd.DataFrame) -> go.Figure:
    """Each calendar year as its own ribbon: day of year × year × altitude, reboosts as glowing markers."""
    s = alt.asfreq("D")                                   # gaps become breaks in the line, not straight joins
    lo, hi = float(alt.min()), float(alt.max())
    fig = go.Figure()
    years = sorted(s.index.year.unique())
    for y in years:
        d = s[s.index.year == y]
        fig.add_trace(go.Scatter3d(
            x=d.index.dayofyear, y=np.full(len(d), y), z=d.to_numpy(), mode="lines", name=str(y), showlegend=False,
            line=dict(width=5, color=d.to_numpy(), colorscale=SPACE_SCALE, cmin=lo, cmax=hi),
            customdata=d.index.strftime("%d %b %Y"),
            hovertemplate="%{customdata}<br>%{z:.2f} km<extra></extra>", connectgaps=False))
    if len(events):
        ev = events.dropna(subset=["end_date", "altitude_after_km"])
        fig.add_trace(go.Scatter3d(
            x=ev["end_date"].dt.dayofyear, y=ev["end_date"].dt.year, z=ev["altitude_after_km"], mode="markers",
            name="Reboost", marker=dict(size=4, color=BURN, symbol="diamond", line=dict(color="#FFE1C9", width=1)),
            customdata=np.stack([ev["end_date"].dt.strftime("%d %b %Y"), ev["jump_km"]], axis=-1),
            hovertemplate="Reboost %{customdata[0]}<br>+%{customdata[1]:.2f} km<extra></extra>"))
    return _scene_layout(fig, "The sawtooth in 3D: every year side by side (drag to rotate)", 600, dict(
        xaxis=dict(_scene_axis, title="Day of year", range=[1, 366]),
        yaxis=dict(_scene_axis, title="Year", tickvals=years, ticktext=[str(y) for y in years]),
        zaxis=dict(_scene_axis, title="Altitude (km)"),
        aspectmode="manual", aspectratio=dict(x=1.7, y=1.35, z=0.62),
        camera=dict(eye=dict(x=1.55, y=-1.55, z=0.72), center=dict(x=0, y=0, z=-0.12))))


def solar_3d(merged: pd.DataFrame) -> go.Figure:
    """Decay rate against time and F10.7 flux, with drop lines to the floor so depth reads clearly."""
    m = merged.dropna(subset=["interval_start", "f107_mean_sfu", "decay_km_per_month"])
    floor = float(min(0.0, m["decay_km_per_month"].min()))
    xs, ys, zs = [], [], []
    for x, y, z in zip(m["interval_start"], m["f107_mean_sfu"], m["decay_km_per_month"]):
        xs += [x, x, None]
        ys += [y, y, None]
        zs += [floor, z, None]
    fig = go.Figure([
        go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", line=dict(color="rgba(167,139,250,0.35)", width=2),
                     hoverinfo="skip", showlegend=False),
        go.Scatter3d(x=m["interval_start"], y=m["f107_mean_sfu"], z=m["decay_km_per_month"], mode="markers",
                     name="Decay interval",
                     marker=dict(size=5.5, color=m["f107_mean_sfu"], colorscale=FLUX_SCALE, opacity=0.95,
                                 line=dict(color="rgba(255,255,255,0.4)", width=0.5),
                                 colorbar=dict(title=dict(text="F10.7<br>sfu", font=dict(color=MUTED, size=11)),
                                               tickfont=dict(color=MUTED, size=10), thickness=10, len=0.6, x=0.93)),
                     hovertemplate="%{x|%d %b %Y}<br>F10.7 %{y:.0f} sfu<br>decay %{z:.2f} km/month<extra></extra>"),
    ])
    return _scene_layout(fig, "Decay, solar flux and time in one view (drag to rotate)", 560, dict(
        xaxis=dict(_scene_axis, title="Interval start"),
        yaxis=dict(_scene_axis, title="Mean F10.7 (sfu)"),
        zaxis=dict(_scene_axis, title="Decay (km/month)"),
        aspectmode="manual", aspectratio=dict(x=1.6, y=1.1, z=0.75),
        camera=dict(eye=dict(x=1.6, y=-1.6, z=0.8))))
