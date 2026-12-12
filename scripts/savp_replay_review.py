"""Local, offline evidence timeline and side-by-side reasoning for audited Dev45 runs."""
from html import escape
from statistics import median

from scripts.savp_gate_dev45 import keyed


def position(row):
    events = row['injection_events']
    return events[0]['committed_tokens'] if events else None


def review(folder, rows):
    names = ['savp_static', 'replay_fixed', 'replay_entropy']
    base, fixed, entropy = [keyed([r for r in rows if r['condition'] == n]) for n in names]
    order = sorted(base, key=lambda k: base[k]['think_end_step'])
    scale = max(base[k]['think_end_step'] for k in order)
    html = ['''<!doctype html><html lang="zh"><meta charset="utf-8">
<title>SAVER · 推理对照</title><style>
body{font:16px/1.55 system-ui;color:#182f42;background:#f5f7fa;max-width:1200px;margin:3em auto;padding:0 2vw}
details,header{background:white;padding:12px 18px;margin:5px;border-radius:8px}
summary{cursor:pointer;display:grid;grid-template-columns:4em minmax(8em,1fr) 5em 9em 6em;align-items:center}
section{display:grid;grid-template-columns:repeat(3,1fr);gap:20px}
article,p{white-space:pre-wrap;overflow-wrap:anywhere}
img{float:right;max-width:28%;max-height:175px}section{clear:both}
i{display:block;height:4px;background:#c8d7e1;position:relative;margin-right:15px}
b{position:absolute;transform:translate(-50%,-50%);top:50%}
.fixed{color:#ba5209}.entropy{color:#006f70}small{color:#51647a}
@media(max-width:740px){section{display:block}summary{font-size:12px;grid-template-columns:3em 1fr 4em 7em 5em}}
</style><header><h1>SAVER · 推理对照</h1>
点击题号所在行展开局部图、问题和三组输出。灰线为 E2 思考长度，按长度升序排列。
<span class="fixed">● 固定</span> 与 <span class="entropy">◆ 熵触发</span> 标记已写入的 token 数。
两者重合时看右侧数值。方括号中的重放标记仅供复盘，step 从 0 开始。
<div style="margin-top:1em"><summary>题号<span>时间线</span><span>长度</span><span>固定 / 熵</span><span>E2 E3 E4</span></summary></div></header>''']
    for k in order:
        a, b, c = base[k], fixed[k], entropy[k]
        n, x, y = a['think_end_step'], position(b), position(c)
        if x and x == y and b['decoded_ids'] != c['decoded_ids']:
            raise ValueError(f'{k}: divergent greedy outputs at identical replay position')
        html.append(f'<details><summary>#{int(k.split("_")[-1])}<span><i style="width:{100*n/scale}%">')
        for t, cls, mark in [(x, 'fixed', '●'), (y, 'entropy', '◆')]:
            if t:
                html.append(f'<b class="{cls}" style="left:{100*t/n}%">{mark}</b>')
        answers = '　'.join(escape(str(r['pred'])) for r in (a, b, c))
        html.append(f'</i></span><span>{n}</span><span>{x or "–"} / {y or "–"}</span><span>{answers}</span></summary>')
        crop = folder / 'pool_crops' / f'{k}__savp_static__slot1.png'
        if crop.is_file():
            html.append(f'<img alt="局部图 A" src="{escape(str(crop.relative_to(folder)))}">')
        html.append(f'<p>{escape(a["question"])}\n标注 {escape(str(a["gold"]))} · {escape(a["crop_plan"]["reason"])}</p><section>')
        for name, r in zip(['E2 静态', 'E3 固定', 'E4 熵触发'], [a, b, c]):
            diff = next((j for j, (u, v) in enumerate(zip(a['decoded_ids'], r['decoded_ids'])) if u != v),
                        min(a['generated_tokens'], r['generated_tokens']))
            note = '与 E2 相同' if a['decoded_ids'] == r['decoded_ids'] else f'第 {diff+1} 个 token 起变化'
            html.append(f'<article><strong>{name} · {r["generated_tokens"]} tokens</strong>\n'
                        f'<small>{note if r is not a else "基准"}</small>\n'
                        f'{escape(r["annotated_output"] if position(r) else r["output"])}</article>')
        html.append('</section></details>')
    (folder / 'review.html').write_text('\n'.join(html) + '</html>', encoding='utf-8')
    both = [k for k in order if position(fixed[k]) and position(entropy[k])]
    different = [k for k in both if position(fixed[k]) != position(entropy[k])]
    medians = []
    for arm in (fixed, entropy):
        times = [position(r) for r in arm.values() if position(r)]
        medians.append(median(times) if times else None)
    return dict(both=len(both), different_positions=different,
                changed_between_modes=[k for k in different if fixed[k]['output'] != entropy[k]['output']],
                median_positions=medians)
