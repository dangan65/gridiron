"""The board's look: an app shell (sidebar + top bar + views) and small components.

Static HTML with inline CSS and a little vanilla JS — no server, no CDN, opens from disk
(PROJECT.md: no web server). Views switch by URL hash; tables sort and filter in place;
a player drawer shows the per-player panel.
"""

from __future__ import annotations

import html
from collections.abc import Iterable, Sequence

POSITION_COLORS = {"QB": "qb", "RB": "rb", "WR": "wr", "TE": "te", "K": "k", "D/ST": "dst"}

CSS = r"""
:root{
  --bg:#f3f5f9; --panel:#ffffff; --panel-2:#f8fafc; --ink:#0f172a; --ink-2:#475569; --ink-3:#94a3b8;
  --line:#e2e8f0; --brand:#ff6b2c; --brand-ink:#ffffff; --accent:#2563eb; --accent-soft:#e8f0fe;
  --side:#0b1626; --side-2:#13233a; --side-ink:#cbd5e1; --side-ink-2:#7c8ba1;
  --good:#16a34a; --good-soft:#e7f7ed; --warn:#d97706; --warn-soft:#fff4e0; --bad:#dc2626; --bad-soft:#fdecec;
  --qb:#e5484d; --rb:#2f9e5e; --wr:#3b6fe0; --te:#f07a1f; --k:#8b5cf6; --dst:#64748b;
  --shadow:0 1px 2px rgba(15,23,42,.06),0 4px 16px rgba(15,23,42,.05);
  --radius:12px;
}
@media (prefers-color-scheme:dark){:root{
  --bg:#0b1220; --panel:#111a2b; --panel-2:#0f1727; --ink:#e5e9f0; --ink-2:#a3b0c2; --ink-3:#6b7a90;
  --line:#1f2b3f; --accent:#6ea0ff; --accent-soft:#16243d; --side:#070e1a; --side-2:#0f1b2e;
  --good-soft:#0f2a1b; --warn-soft:#2c2110; --bad-soft:#2d1416; --shadow:0 1px 2px rgba(0,0,0,.4);
}}
*{box-sizing:border-box}
html,body{margin:0;height:100%}
body{font:14px/1.45 -apple-system,BlinkMacSystemFont,"Inter","Segoe UI",Roboto,Helvetica,Arial,sans-serif;
  background:var(--bg);color:var(--ink);display:flex;min-height:100vh}
a{color:var(--accent);text-decoration:none} a:hover{text-decoration:underline}
code{background:var(--panel-2);border:1px solid var(--line);padding:1px 5px;border-radius:5px;font-size:.85em}

/* sidebar */
.side{width:248px;flex:0 0 248px;background:var(--side);color:var(--side-ink);display:flex;flex-direction:column;
  position:sticky;top:0;height:100vh;overflow-y:auto;align-self:flex-start}
.brand{display:flex;align-items:center;gap:10px;padding:20px 20px 18px;border-bottom:1px solid var(--side-2)}
.brand .logo{width:34px;height:34px;border-radius:9px;background:var(--brand);display:grid;place-items:center;
  color:#fff;font-weight:800;font-size:18px}
.brand .name{font-weight:750;font-size:17px;color:#fff;letter-spacing:.2px}
.brand .tag{font-size:11px;color:var(--side-ink-2)}
.navgroup{padding:14px 12px 4px;font-size:10.5px;letter-spacing:1.1px;text-transform:uppercase;color:var(--side-ink-2)}
.nav{list-style:none;margin:0;padding:0 10px}
.nav a{display:flex;align-items:center;gap:11px;padding:9px 12px;margin:2px 0;border-radius:9px;color:var(--side-ink);
  font-weight:550;text-decoration:none}
.nav a svg{width:18px;height:18px;flex:0 0 18px;opacity:.85}
.nav a:hover{background:var(--side-2);color:#fff}
.nav a.active{background:linear-gradient(90deg,rgba(255,107,44,.22),rgba(255,107,44,.06));color:#fff;
  box-shadow:inset 3px 0 0 var(--brand)}
.nav .count{margin-left:auto;font-size:11px;background:var(--side-2);padding:1px 7px;border-radius:10px;color:var(--side-ink)}
.side .foot{margin-top:auto;padding:16px 20px;font-size:11.5px;color:var(--side-ink-2);border-top:1px solid var(--side-2)}

/* main */
.main{flex:1;min-width:0;display:flex;flex-direction:column}
.top{position:sticky;top:0;z-index:5;background:var(--panel);border-bottom:1px solid var(--line);
  display:flex;align-items:center;gap:14px;padding:12px 28px}
.top h1{font-size:18px;margin:0;font-weight:750}
.top .sub{color:var(--ink-2);font-size:12.5px}
.top .spacer{flex:1}
.chip{display:inline-flex;align-items:center;gap:6px;padding:4px 10px;border-radius:999px;font-size:12px;
  font-weight:600;background:var(--panel-2);border:1px solid var(--line);color:var(--ink-2);white-space:nowrap}
.chip.good{background:var(--good-soft);color:var(--good);border-color:transparent}
.chip.warn{background:var(--warn-soft);color:var(--warn);border-color:transparent}
.chip.bad{background:var(--bad-soft);color:var(--bad);border-color:transparent}
.chip .dot{width:7px;height:7px;border-radius:50%;background:currentColor}
.menu-btn{display:none;border:0;background:none;color:var(--ink);font-size:22px;cursor:pointer}
.content{padding:24px 28px 60px;max-width:1320px;width:100%}
.view{display:none} .view.active{display:block}
.view h2{font-size:21px;margin:0 0 4px;font-weight:750}
.view .lede{color:var(--ink-2);margin:0 0 18px;max-width:880px}

/* cards & kpis */
.grid{display:grid;gap:16px}
.g4{grid-template-columns:repeat(4,minmax(0,1fr))} .g3{grid-template-columns:repeat(3,minmax(0,1fr))}
.g2{grid-template-columns:repeat(2,minmax(0,1fr))}
.card{background:var(--panel);border:1px solid var(--line);border-radius:var(--radius);box-shadow:var(--shadow);
  padding:16px 18px;margin-bottom:16px}
.card h3{margin:0 0 10px;font-size:14.5px;font-weight:700;display:flex;align-items:center;gap:8px}
.card h3 .muted{font-weight:500}
.card h3 svg{width:18px;height:18px;flex:0 0 18px;color:var(--brand)}
.kpi{background:var(--panel);border:1px solid var(--line);border-radius:var(--radius);box-shadow:var(--shadow);padding:14px 16px}
.kpi .label{font-size:11.5px;text-transform:uppercase;letter-spacing:.7px;color:var(--ink-3);font-weight:650}
.kpi .value{font-size:24px;font-weight:780;margin-top:4px}
.kpi .hint{font-size:12px;color:var(--ink-2);margin-top:2px}
.kpi.good .value{color:var(--good)} .kpi.warn .value{color:var(--warn)} .kpi.bad .value{color:var(--bad)}
.callout{border-radius:10px;padding:12px 14px;margin:0 0 14px;border:1px solid var(--line);background:var(--panel-2);font-size:13.5px}
.callout.warn{background:var(--warn-soft);border-color:transparent} .callout.bad{background:var(--bad-soft);border-color:transparent}
.callout.good{background:var(--good-soft);border-color:transparent} .callout.info{background:var(--accent-soft);border-color:transparent}
.muted{color:var(--ink-2)} .small{font-size:12px}

/* tables */
.toolbar{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:0 0 10px}
.search{flex:0 1 260px;border:1px solid var(--line);background:var(--panel);color:var(--ink);border-radius:9px;padding:8px 11px;font:inherit}
.seg{display:inline-flex;background:var(--panel-2);border:1px solid var(--line);border-radius:9px;padding:3px}
.seg button{border:0;background:none;color:var(--ink-2);font:inherit;font-weight:650;padding:5px 11px;border-radius:7px;cursor:pointer}
.seg button.on{background:var(--panel);color:var(--ink);box-shadow:var(--shadow)}
.tablewrap{overflow-x:auto;border:1px solid var(--line);border-radius:10px;background:var(--panel)}
table.t{border-collapse:separate;border-spacing:0;width:100%;font-size:13px}
table.t th{position:sticky;top:0;background:var(--panel-2);color:var(--ink-2);font-size:11.5px;text-transform:uppercase;
  letter-spacing:.5px;font-weight:700;text-align:right;padding:9px 10px;border-bottom:1px solid var(--line);white-space:nowrap;cursor:pointer;user-select:none}
table.t th.l,table.t td.l{text-align:left}
table.t th[data-sort]::after{content:" ↕";opacity:.35} table.t th.asc::after{content:" ↑";opacity:.9} table.t th.desc::after{content:" ↓";opacity:.9}
table.t td{padding:8px 10px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
table.t tr:last-child td{border-bottom:0}
table.t tbody tr:hover{background:var(--panel-2)}
table.t td.num{font-variant-numeric:tabular-nums}
.rank{color:var(--ink-3);font-weight:650;width:28px}
.player{display:flex;align-items:center;gap:8px}
.player a{color:var(--ink);font-weight:650}
.player .team{color:var(--ink-3);font-size:12px}
.pos{display:inline-block;min-width:30px;text-align:center;font-size:10.5px;font-weight:800;color:#fff;border-radius:5px;padding:2px 5px;letter-spacing:.3px}
.pos.qb{background:var(--qb)} .pos.rb{background:var(--rb)} .pos.wr{background:var(--wr)} .pos.te{background:var(--te)}
.pos.k{background:var(--k)} .pos.dst{background:var(--dst)} .pos.flex{background:#334155}
.tag{display:inline-block;font-size:10.5px;font-weight:750;padding:2px 7px;border-radius:999px;margin-left:4px}
.tag.out{background:var(--bad);color:#fff} .tag.q{background:var(--warn);color:#fff} .tag.new{background:var(--good);color:#fff}
.tag.bye{background:var(--panel-2);color:var(--ink-2);border:1px solid var(--line)}
.prob{display:inline-block;min-width:44px;padding:2px 6px;border-radius:6px;font-weight:650}
.p5{background:#1f9d55;color:#fff}.p4{background:#57b97a;color:#fff}.p3{background:#cfe9d8;color:#14532d}
.p2{background:var(--panel-2);color:var(--ink-2)}.p1{color:var(--ink-3)}
.excl{color:var(--ink-3);font-style:italic}
.bar{position:relative;height:6px;background:var(--panel-2);border-radius:4px;width:70px;display:inline-block;vertical-align:middle;margin-left:6px}
.bar i{position:absolute;left:0;top:0;bottom:0;border-radius:4px;background:var(--accent)}
.change td{background:color-mix(in srgb,var(--good-soft) 70%,transparent)}
.player a.newsflag,.newsflag{font-size:11px;font-weight:650;color:var(--accent);margin-left:2px}

/* drawer */
.drawer{position:fixed;top:0;right:0;bottom:0;width:min(520px,94vw);background:var(--panel);border-left:1px solid var(--line);
  box-shadow:-12px 0 40px rgba(15,23,42,.18);transform:translateX(105%);transition:transform .22s ease;z-index:20;overflow-y:auto;padding:22px}
.drawer.open{transform:none}
.drawer .close{position:absolute;top:14px;right:14px;border:0;background:var(--panel-2);border-radius:8px;width:32px;height:32px;cursor:pointer;color:var(--ink);font-size:18px}
.scrim{position:fixed;inset:0;background:rgba(2,6,23,.35);opacity:0;pointer-events:none;transition:opacity .2s;z-index:15}
.scrim.open{opacity:1;pointer-events:auto}
.drawer table{border-collapse:collapse;width:100%;font-size:13px;margin:6px 0 14px}
.drawer th,.drawer td{border-bottom:1px solid var(--line);padding:5px 6px;text-align:right}
.drawer th:first-child,.drawer td:first-child{text-align:left}
.drawer ul{padding-left:18px} .drawer .src{color:var(--ink-3);font-size:12px}
.gap-ok{color:var(--good)} .gap-warn{color:var(--bad)}
details.newsitem{margin:6px 0} details.newsitem summary{cursor:pointer;font-weight:650}
details.newsitem:target{outline:2px solid var(--brand);border-radius:6px}
.newslist{margin:4px 0 8px 18px;font-size:13px} .newslist li{margin:3px 0}

@media (max-width:1100px){.g4{grid-template-columns:repeat(2,minmax(0,1fr))}.g3{grid-template-columns:1fr}}
@media (max-width:860px){
  .side{position:fixed;left:0;top:0;z-index:30;transform:translateX(-102%);transition:transform .2s}
  .side.open{transform:none}
  .menu-btn{display:block}
  .content{padding:16px}
  .top{padding:10px 16px}
  .g2,.g4{grid-template-columns:1fr}
  .top .sub{display:none}
  .top h1{font-size:16px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:52vw}
  .top .chip+.chip{display:none}
}
"""

JS = r"""
(function(){
  const views=[...document.querySelectorAll('.view')], links=[...document.querySelectorAll('.nav a')];
  function show(id){
    if(!document.getElementById('v-'+id)) id=views[0].id.slice(2);
    views.forEach(v=>v.classList.toggle('active',v.id==='v-'+id));
    links.forEach(a=>a.classList.toggle('active',a.getAttribute('href')==='#'+id));
    document.querySelector('.side').classList.remove('open');
    const t=document.getElementById('v-'+id).dataset.title; if(t) document.getElementById('viewtitle').textContent=t;
    window.scrollTo(0,0);
  }
  function route(){
    const h=location.hash.slice(1);
    if(h.startsWith('news-')||h.startsWith('p-')){
      if(h.startsWith('p-')) return openPlayer(h.slice(2));
      show('news'); const el=document.getElementById(h); if(el){el.open=true; el.scrollIntoView({block:'center'});} return;
    }
    show(h||views[0].id.slice(2));
  }
  window.addEventListener('hashchange',route); route();
  document.querySelector('.menu-btn')?.addEventListener('click',()=>document.querySelector('.side').classList.toggle('open'));

  // sortable tables
  document.querySelectorAll('table.t').forEach(tbl=>{
    tbl.querySelectorAll('th[data-sort]').forEach((th,ci)=>{
      th.addEventListener('click',()=>{
        const idx=[...th.parentNode.children].indexOf(th), body=tbl.tBodies[0];
        const asc=!th.classList.contains('asc');
        tbl.querySelectorAll('th').forEach(h=>h.classList.remove('asc','desc'));
        th.classList.add(asc?'asc':'desc');
        const rows=[...body.rows];
        rows.sort((a,b)=>{
          const x=a.cells[idx].dataset.v??a.cells[idx].textContent, y=b.cells[idx].dataset.v??b.cells[idx].textContent;
          const nx=parseFloat(x), ny=parseFloat(y);
          const r=(!isNaN(nx)&&!isNaN(ny))?nx-ny:String(x).localeCompare(String(y));
          return asc?r:-r;
        });
        rows.forEach(r=>body.appendChild(r));
      });
    });
  });

  // search + position filters
  document.querySelectorAll('[data-filter-for]').forEach(ctrl=>{
    const tbl=document.getElementById(ctrl.dataset.filterFor);
    const search=ctrl.querySelector('.search'), seg=ctrl.querySelector('.seg');
    let pos='ALL';
    function apply(){
      const q=(search?.value||'').toLowerCase();
      [...tbl.tBodies[0].rows].forEach(r=>{
        const okp=pos==='ALL'||r.dataset.pos===pos||(pos==='FLEX'&&['RB','WR','TE'].includes(r.dataset.pos));
        const okq=!q||r.textContent.toLowerCase().includes(q);
        r.style.display=(okp&&okq)?'':'none';
      });
    }
    search?.addEventListener('input',apply);
    seg?.querySelectorAll('button').forEach(b=>b.addEventListener('click',()=>{
      seg.querySelectorAll('button').forEach(x=>x.classList.remove('on')); b.classList.add('on'); pos=b.dataset.pos; apply();
    }));
  });

  // player drawer
  const drawer=document.querySelector('.drawer'), scrim=document.querySelector('.scrim'), body=drawer.querySelector('.dbody');
  function openPlayer(pid){
    const tpl=document.getElementById('tpl-'+pid);
    body.innerHTML=tpl?tpl.innerHTML:'<p class="muted">No detail for this player yet.</p>';
    drawer.classList.add('open'); scrim.classList.add('open');
  }
  function close(){drawer.classList.remove('open'); scrim.classList.remove('open');
    if(location.hash.startsWith('#p-')) history.replaceState(null,'',location.pathname+'#'+(document.querySelector('.view.active')?.id.slice(2)||''));}
  document.addEventListener('click',e=>{const a=e.target.closest('a[data-player]'); if(a){e.preventDefault(); openPlayer(a.dataset.player);}});
  drawer.querySelector('.close').addEventListener('click',close); scrim.addEventListener('click',close);
  document.addEventListener('keydown',e=>{if(e.key==='Escape') close();});
})();
"""

ICONS = {
    "dashboard": '<path d="M3 13h8V3H3zm10 8h8V11h-8zM3 21h8v-6H3zm10-18v6h8V3z"/>',
    "team": '<path d="M16 11a4 4 0 1 0-4-4 4 4 0 0 0 4 4zm-8 0a3 3 0 1 0-3-3 3 3 0 0 0 3 3zm0 2c-2.7 0-8 1.3-8 4v3h8v-3c0-1.1.6-2.1 1.6-2.9A11 11 0 0 0 8 13zm8 0c-2.7 0-8 1.3-8 4v3h16v-3c0-2.7-5.3-4-8-4z"/>',
    "waivers": '<path d="M12 2 2 7l10 5 10-5zm0 13L4.2 11 2 12l10 5 10-5-2.2-1zm0 5-7.8-4L2 17l10 5 10-5-2.2-1z"/>',
    "projections": '<path d="M3 3v18h18v-2H5V3zm4 12h2v3H7zm4-5h2v8h-2zm4-4h2v12h-2z"/>',
    "probabilities": '<path d="M12 2a10 10 0 1 0 10 10A10 10 0 0 0 12 2zm1 15h-2v-2h2zm0-4h-2V7h2z"/>',
    "news": '<path d="M4 4h13v14a2 2 0 0 0 2 2H6a2 2 0 0 1-2-2zm15 4h1v10a1 1 0 0 1-2 0V8zM7 7v3h7V7zm0 5v2h7v-2zm0 4v2h5v-2z"/>',
    "beneficiaries": '<path d="M7 7h10v3l4-4-4-4v3H5v6h2zm10 10H7v-3l-4 4 4 4v-3h12v-6h-2z"/>',
    "model": '<path d="M19.4 13a7.5 7.5 0 0 0 0-2l2.1-1.6-2-3.5-2.5 1a7 7 0 0 0-1.7-1L15 3h-4l-.3 2.9a7 7 0 0 0-1.7 1l-2.5-1-2 3.5L6.6 11a7.5 7.5 0 0 0 0 2l-2.1 1.6 2 3.5 2.5-1a7 7 0 0 0 1.7 1L11 21h4l.3-2.9a7 7 0 0 0 1.7-1l2.5 1 2-3.5zM13 15a3 3 0 1 1 3-3 3 3 0 0 1-3 3z"/>',
    "players": '<path d="M12 12a5 5 0 1 0-5-5 5 5 0 0 0 5 5zm0 2c-3.3 0-10 1.7-10 5v3h20v-3c0-3.3-6.7-5-10-5z"/>',
}


def esc(x: object) -> str:
    return html.escape("" if x is None else str(x))


def icon(name: str) -> str:
    return f'<svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">{ICONS.get(name, "")}</svg>'


def pos_pill(pos: str | None) -> str:
    p = pos or "?"
    return f'<span class="pos {POSITION_COLORS.get(p, "flex")}">{esc(p)}</span>'


def status_tag(status: str | None) -> str:
    if status in ("Out", "Doubtful"):
        return f'<span class="tag out">{esc(status[0] if status == "Out" else "D")}</span>'
    if status == "Questionable":
        return '<span class="tag q">Q</span>'
    return ""


def prob_cell(p: float | None, title: str = "") -> str:
    if p is None or p != p:
        return '<td class="excl" data-v="-1" title="Not served (D-0036)">excl.</td>'
    k = 5 if p >= 0.8 else 4 if p >= 0.65 else 3 if p >= 0.5 else 2 if p >= 0.3 else 1
    return f'<td class="num" data-v="{p:.4f}"><span class="prob p{k}">{p:.0%}</span></td>'


def num(v: float | None, fmt: str = "{:.1f}") -> str:
    if v is None or v != v:
        return '<td class="num" data-v="-1">—</td>'
    return f'<td class="num" data-v="{v:.4f}">{fmt.format(v)}</td>'


def kpi(label: str, value: str, hint: str = "", tone: str = "") -> str:
    return f'<div class="kpi {tone}"><div class="label">{esc(label)}</div><div class="value">{value}</div><div class="hint">{hint}</div></div>'


def card(title: str, body: str, extra: str = "") -> str:
    return f'<div class="card"><h3>{title}{extra}</h3>{body}</div>'


def callout(kind: str, body: str) -> str:
    return f'<div class="callout {kind}">{body}</div>'


def table(table_id: str, headers: Sequence[tuple[str, str]], rows: Iterable[str]) -> str:
    """``headers``: (label, css class) — class ``l`` left-aligns; every header sorts."""
    th = "".join(f'<th class="{c}" data-sort>{esc(h)}</th>' for h, c in headers)
    return f'<div class="tablewrap"><table class="t" id="{table_id}"><thead><tr>{th}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def toolbar(table_id: str, positions: Sequence[str] = ("ALL", "QB", "RB", "WR", "TE", "FLEX"), search: bool = True) -> str:
    seg = "".join(f'<button data-pos="{p}" class="{"on" if p == "ALL" else ""}">{p}</button>' for p in positions)
    s = '<input class="search" type="search" placeholder="Search players, teams…">' if search else ""
    return f'<div class="toolbar" data-filter-for="{table_id}">{s}<div class="seg">{seg}</div></div>'


def player_cell(pid: str, name: str, pos: str | None, team: str | None, opp: str | None, extra: str = "") -> str:
    matchup = f"{esc(team)} vs {esc(opp)}" if opp else esc(team)
    return (f'<td class="l" data-v="{esc(name)}"><div class="player">{pos_pill(pos)}'
            f'<a href="#p-{esc(pid)}" data-player="{esc(pid)}">{esc(name)}</a>{extra}'
            f'<span class="team">{matchup}</span></div></td>')


def shell(title: str, subtitle: str, nav: list[tuple[str, str, str, str]], views: list[str],
          chips: str, drawer_templates: str, foot: str) -> str:
    """``nav``: (view_id, label, icon, count-or-empty), grouped by a leading '#group' entry."""
    items = []
    for vid, label, ic, count in nav:
        if vid.startswith("#group"):
            items.append(f'</ul><div class="navgroup">{esc(label)}</div><ul class="nav">')
            continue
        c = f'<span class="count">{esc(count)}</span>' if count else ""
        items.append(f'<li><a href="#{vid}">{icon(ic)}<span>{esc(label)}</span>{c}</a></li>')
    nav_html = '<ul class="nav">' + "".join(items) + "</ul>"
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>{esc(title)}</title><style>{CSS}</style></head><body>"
        f"<aside class='side'><div class='brand'><div class='logo'>G</div><div><div class='name'>Gridiron</div>"
        f"<div class='tag'>Projections, not picks</div></div></div>{nav_html}<div class='foot'>{foot}</div></aside>"
        f"<div class='main'><header class='top'><button class='menu-btn' aria-label='Menu'>☰</button>"
        f"<div><h1 id='viewtitle'>{esc(title)}</h1><div class='sub'>{subtitle}</div></div><div class='spacer'></div>{chips}</header>"
        f"<div class='content'>{''.join(views)}</div></div>"
        f"<div class='scrim'></div><aside class='drawer' aria-label='Player detail'><button class='close' aria-label='Close'>×</button>"
        f"<div class='dbody'></div></aside>{drawer_templates}"
        f"<script>{JS}</script></body></html>"
    )
