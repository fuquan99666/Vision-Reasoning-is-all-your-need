"""Compare six audited Dev45 policies and inspect exact text at the insertion boundary."""
import json
from html import escape
from statistics import median

from scripts.savp_check_views import OUT, audit_results, check, keyed, read

ROOT = OUT.parent
MODES = {
    'E2': 'savp_static', 'A': 'replay_entropy', 'G': 'replay_global',
    'G+A': 'replay_joint', 'L': 'replay_local_pool', 'G+L': 'replay_joint_pool',
}


def compare(a, b, keys):
    diff = [k for k in keys if a[k]['output'] != b[k]['output']]
    return dict(n=len(keys), changed_text=diff,
                changed_answer=[k for k in keys if a[k]['pred'] != b[k]['pred']],
                rescued=[k for k in keys if a[k]['score'] < b[k]['score']],
                harmed=[k for k in keys if a[k]['score'] > b[k]['score']],
                generated_delta=sum(b[k]['generated_tokens']-a[k]['generated_tokens'] for k in keys))


def results():
    plans = keyed(read(ROOT / 'pool/audit.jsonl'))
    records = audit_results(ROOT / 'paired_full')[0]
    for name in ('joint45', 'pool45'):
        check(ROOT / name)
        records.extend(audit_results(ROOT / name)[0])
    arms = {name: keyed([r for r in records if r['condition'] == mode]) for name, mode in MODES.items()}
    keys = list(plans)
    if len(keys) != 45 or any(arm.keys() != plans.keys() for arm in arms.values()):
        raise ValueError('Missing or extra Dev45 IDs')
    changed = [k for k in keys if plans[k]['selected'] in ('context', 'detail')]
    summary = {}
    for label, arm in arms.items():
        selected = [r for r in arm.values() if r['n_injections']]
        summary[label] = dict(correct=sum(r['score'] for r in arm.values()),
                              inserted=len(selected), visual=sum(r['replay_visual_tokens'] for r in selected),
                              generated=sum(r['generated_tokens'] for r in arm.values()),
                              median_generated=median(r['generated_tokens'] for r in arm.values()),
                              unparsed=sum(r['unparsed'] for r in arm.values()),
                              truncated=sum(r['truncated'] for r in arm.values()),
                              generation_seconds=round(sum(r['generation_s'] for r in arm.values()), 2),
                              **compare(arms['E2'], arm, keys))
    pairs = {}
    for x, y in [('A','G+A'), ('G','G+A'), ('L','G+L'), ('A','L'), ('G+A','G+L')]:
        subset = keys
        if (x, y) in [('A','L'), ('G+A','G+L')]:
            subset = changed
            for k in set(keys) - set(changed):
                if arms[x][k]['decoded_ids'] != arms[y][k]['decoded_ids']:
                    raise ValueError(f'{k}: identical images but divergent outputs: {x} / {y}')
        pairs[f'{x} to {y}'] = compare(arms[x], arms[y], subset)
    data = dict(summary=summary, changed=changed, pairs=pairs)
    (ROOT / 'views_summary.json').write_text(json.dumps(data, indent=2))
    render(plans, arms, summary, changed)
    return data


def render(plans, arms, summary, changed):
    html = ['''<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>SAVER · 全局与局部证据</title>
<style>
body{background:#eff3f4;color:#153544;font:16px/1.55 system-ui;max-width:1280px;margin:32px auto;padding:0 2vw}
header,details{background:white;padding:16px 22px;border-radius:10px;margin:7px}
summary,button{cursor:pointer}summary{font-weight:650}
table{border-collapse:collapse;width:100%;text-align:left}th,td{border-bottom:1px solid #dde7ea;padding:7px}
button{background:#165564;color:white;border:none;border-radius:6px;padding:8px;margin:4px}
section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(320px,100%),1fr));gap:15px}
article,figure{background:#f2f6f7;padding:14px;margin:0;overflow-wrap:anywhere}
pre{font:inherit;white-space:pre-wrap;margin:8px 0}
img{max-width:100%;height:220px;object-fit:contain}
small{color:#537281}.bad{color:#a8371d}mark{background:#ffe6a8}
</style><header><small>SAVER　/　VStar Dev45　/　Qwen3-VL-8B-Thinking</small>
<h1>重新看全图，还是换一张局部图？</h1>
<p>E2 是静态基线。G 为原图，A 为首选局部图，L 为按当前推理前缀选择的图。每行表示一次触发时追加的内容。未触发时沿用静态输入。</p>
<table><tr><th>策略</th><th>答对 / 45</th><th>重放</th><th>新增视觉 token</th><th>生成 token</th><th>文本变化 / 45</th></tr>''']
    for name, s in summary.items():
        html.append(f'<tr><td>{name}</td><td>{int(s["correct"])}</td><td>{s["inserted"]}</td>'
                    f'<td>{s["visual"]:,}</td><td>{s["generated"]:,}</td><td>{len(s["changed_text"])}</td></tr>')
    html.append('''</table><p>展开查看原图链接、实际裁剪和模型输出。黄色标记为插图位置，红色表示评分为错。图片按显示区域缩放，点击查看原尺寸。</p>
<button onclick="showRows('')">全部</button><button onclick="showRows('switch')">实际换图</button>
<button onclick="showRows('answer')">选项变化</button><button onclick="showRows('replay')">已重放</button></header>
<script>function showRows(c){document.querySelectorAll('details').forEach(d=>d.hidden=!!c&&!d.classList.contains(c))}</script>''')
    manifest = keyed(read(OUT / 'dev45.jsonl'))
    for k in sorted(plans, key=lambda k: (k not in changed, not plans[k]['selected'], int(k.split('_')[-1]))):
        plan = plans[k]
        base = arms['E2'][k]
        classes = ['switch'] if k in changed else []
        if plan['selected']:
            classes.append('replay')
        if len({arm[k]['pred'] for arm in arms.values()}) > 1:
            classes.append('answer')
        answers = ' · '.join(f'{name} {escape(str(arm[k]["pred"]))}' for name, arm in arms.items())
        html.append(f'<details class="{" ".join(classes)}"><summary>#{k.split("_")[-1]}　{answers}'
                    f'　<small>{plan["selected"] or "未重放"}</small></summary>')
        html.append(f'<pre>{escape(base["question"])}</pre>标注 {escape(str(base["gold"]))}　'
                    f'<a href="../../../data/vstar/{escape(manifest[k]["image"])}">查看原图</a>　'
                    f'已生成 {plan["committed"] or "—"}　选择依据 {escape(plan["reason"])}<section>')
        for name in plan['boxes']:
            path = f'pool/{k}_{name}.png'
            html.append(f'<figure><a href="{path}"><img src="{path}" loading="lazy" alt="{name}"></a>'
                        f'<figcaption>{name} {" · L 选中" if name == plan["selected"] else ""}</figcaption></figure>')
        html.append('</section><section>')
        for name, arm in arms.items():
            r = arm[k]
            color = 'bad' if not r['score'] else ''
            text = escape(r['output'])
            if r['n_injections']:
                t = plan['committed']
                marker = f'[REPLAY {"+".join(r["injection_events"][0].get("views", ["A"]))} @step {t-1}]'
                text = escape(r['annotated_output']).replace(marker, f'<mark>{marker}</mark>')
            html.append(f'<article><strong class="{color}">{name} · {escape(str(r["pred"]))}</strong>'
                        f'　<small>{r["generated_tokens"]} tokens</small><pre>{text}</pre></article>')
        html.append('</section></details>')
    (ROOT / 'views.html').write_text('\n'.join(html) + '</html>', encoding='utf-8')


if __name__ == '__main__':
    print(json.dumps(results()['pairs'], indent=2))
