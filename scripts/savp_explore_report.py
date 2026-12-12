"""Generate audited, paired Dev45 summaries with explicit static reuse."""
from collections import Counter
from html import escape
import json
import re

from scripts.savp_audit_search import audit, read_base
from scripts.savp_splits import DATA, OUT, splits, read, keyed

ARMS = dict(E2='savp_static', E4='replay_entropy', S0='replay_local_pool',
            **{'G+A':'replay_joint'}, B='replay_rebuild', C1='replay_c256', C2='replay_c512',
            S1='replay_s1', S2='replay_s2', Q='replay_search', R1='replay_r1',
            R2='replay_r2', D='replay_demand', T='replay_late', F='replay_adaptive')


def compare(a, b):
    return dict(text=[k for k in a if a[k]['output'] != b[k]['output']],
                answer=[k for k in a if a[k]['pred'] != b[k]['pred']],
                rescued=[k for k in a if a[k]['score'] < b[k]['score']],
                harmed=[k for k in a if a[k]['score'] > b[k]['score']])


def stats(base, arm, mode):
    rows = list(arm.values())
    real = [r for r in rows if r['condition']==mode or (mode=='replay_rebuild' and r['condition']=='replay_rebuild_all')]
    decisions = [r.get('decision',{}) for r in real]
    branches = [d['branch'] for d in decisions if 'branch' in d]
    accepted = [r['id'] for r in real if r.get('decision',{}).get('reason')=='accepted' and r['n_injections']]
    return dict(correct=int(sum(r['score'] for r in rows)), actual=len(real), reused=len(rows)-len(real),
                triggered=sum(r['n_injections'] for r in rows),
                visual=sum(r.get('replay_visual_tokens',0) for r in rows),
                generated=sum(r['generated_tokens'] for r in rows),
                incomplete=[r['id'] for r in rows if r['truncated'] or r['unparsed']],
                hits=accepted, with_A=[k for k in accepted if base[k]['crop_plan']['box']],
                missing_A=[k for k in accepted if not base[k]['crop_plan']['box']],
                searched=sum('windows' in d for d in decisions), calls=sum(d.get('calls',0) for d in decisions),
                candidates=sum(bool(d.get('candidates')) for d in decisions),
                switches=[r['id'] for r in real if r['n_injections'] and
                          r['injection_events'][0].get('views',['A'])[-1] != 'A'],
                reasons=dict(Counter(d['reason'] for d in decisions if d.get('reason'))),
                query_count=len(branches), valid=sum(d['valid'] for d in branches),
                query_tokens=sum(d['tokens'] for d in branches),
                query_ms=round(sum(d['ms'] for d in branches)), search_ms=round(sum(d.get('search_ms',0) for d in decisions)),
                generation_s=round(sum(r['generation_s'] for r in real),2),
                repetitions=sum(len(re.findall(r'\bwait\b',r['output'],re.I)) for r in rows),
                **compare(base,arm))


def render(arms, results, samples):
    html = ['''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>SAVER · 动态重定位</title><style>
body{font:16px/1.55 system-ui;background:#eef2f5;color:#162f44;max-width:1320px;margin:2em auto}
header{overflow:auto}.map{width:min(100%,700px);display:inline-block;position:relative}.map img{width:100%;max-height:none;display:block}.map i{position:absolute;box-sizing:border-box;border:3px solid;box-shadow:0 0 0 1px white}
header,details{background:white;padding:16px 22px;margin:6px;border-radius:10px}
table{width:100%;text-align:left;border-collapse:collapse}th,td{border-bottom:1px solid #dbe4ea;padding:.3em}
summary,button{cursor:pointer}button{background:#175b62;color:white;padding:9px;border:none;margin:3px;border-radius:6px}
section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(340px,100%),1fr));gap:12px}
article{background:#f4f7f8;padding:14px;overflow-wrap:anywhere}pre{white-space:pre-wrap;font:inherit}
img{max-width:100%;max-height:220px}small{color:#476577}.bad{color:#b23625}
</style><header><h1>SAVER · 动态重定位</h1>
<p>E2 静态，E4 重放 A，B 仅重算，C1/C2 压缩全景加 A，S0 规则选图，S1/S2 题干与前缀语义选图。
Q 只用题干重搜，R1 前缀重搜，R2 模型主动查询，D 有需求才重搜，T 等待定位疑问，F 组合。</p>
<table><tr><th>组别</th><th>答对 / 45</th><th>实跑</th><th>重搜</th><th>新框</th><th>插图</th>
<th>视觉增量</th><th>生成量</th><th>文本变化</th></tr>''']
    for name, r in results.items():
        html.append('<tr>'+''.join(f'<td>{v}</td>' for v in [name,r['correct'],r['actual'],r['searched'],
                     len(r['hits']),r['triggered'],r['visual'],r['generated'],len(r['text'])])+'</tr>')
    html.append('''</table><p>文本变化相对 E2，生成量不含 R2、F 独立请求。未进入实验的题显式复用 E2。红色答案为答错，标记不进入模型。原图中橙框为初始 A，青框为 R2 新裁剪。点击图片可看原尺寸。</p>
<button onclick="show('')">全部</button><button onclick="show('new')">采用新框</button>
<button onclick="show('ans')">答案变化</button><button onclick="show('missing')">初始无框</button></header>
<script>function show(tag){document.querySelectorAll('details.case').forEach(d=>d.hidden=!!tag&&!d.classList.contains(tag))}</script>''')
    for key in sorted(samples, key=lambda k: (not any(k in r['hits'] for r in results.values()),
                                            not any(k in r['answer'] for r in results.values()),int(k.split('_')[-1]))):
        base = arms['E2'][key]
        flags = ['case']
        if any(key in r['hits'] for r in results.values()):
            flags.append('new')
        if any(key in r['answer'] for r in results.values()):
            flags.append('ans')
        if not base['crop_plan']['box']:
            flags.append('missing')
        question = escape(base['question'].splitlines()[0])
        html.append(f'<details class="{" ".join(flags)}"><summary><b>#{key.split("_")[-1]} {question}</b>　'
                    f'{base["crop_plan"]["reason"]}　{" ".join(flags[1:])}</summary><pre>{escape(base["question"])}</pre>'
                    f'标注 {escape(str(base["gold"]))}<p>')
        path = escape('../../../../data/vstar/'+samples[key]['image'])
        html.append(f'<a class="map" href="{path}"><img loading="lazy" src="{path}" alt="原图">')
        w,h = base['crop_plan']['image_size']
        old = base['crop_plan']['box']
        new = arms['R2'][key].get('decision',{}).get('selected',{}).get('box')
        for box, color in [(old,'#ff7800'),(new,'#00cec8')]:
            if box:
                x,y,u,v = box
                html.append(f'<i style="left:{100*x/w}%;top:{100*y/h}%;width:{100*(u-x)/w}%;'
                            f'height:{100*(v-y)/h}%;border-color:{color}"></i>')
        html.append('</a> ')
        if old:
            path = f'../pool/{key}_A.png'
            html.append(f'<a href="{path}"><img loading="lazy" src="{path}" alt="A"></a> ')
        if new:
            path = f'ground/pool_crops/{key}__replay_r2__slot2.png'
            html.append(f'<a href="{path}"><img loading="lazy" src="{path}" alt="R2"></a> ')
        html.append('</p><section>')
        for name in ('E2','E4','B','Q','R1','R2','D','T','F','S0','S1','S2','C1','C2','G+A'):
            r = arms[name][key]
            d = r.get('decision',{})
            c = '' if r['score'] else 'bad'
            html.append(f'<article><strong class="{c}">{name} · {escape(str(r["pred"]))} · {r["generated_tokens"]} tokens</strong>')
            if r['condition'] != ARMS[name] and r['condition'] != 'replay_rebuild_all':
                html.append('<p>复用 E2，无可用触发。</p></article>')
                continue
            label = d.get('selected') if isinstance(d.get('selected'),str) else d.get('reason','')
            html.append(f'<p>{escape(d.get("query",""))}　{escape(label)}　{d.get("committed","")}</p>')
            if r['n_injections'] and name in ('S1','S2','Q','R1','R2','D','T','F'):
                folder = 'semantic' if name in ('S1','S2') else {'T':'late','F':'combo'}.get(name,'ground')
                path = f'{folder}/pool_crops/{key}__{r["condition"]}__slot2.png'
                if not (OUT/path).is_file():
                    raise ValueError(path)
                html.append(f'<a href="{path}"><img loading="lazy" src="{path}" alt="重放图"></a>')
            if 'branch' in d:
                branch = d['branch']
                state = '有效格式' if branch['valid'] else '回退到规则查询'
                html.append(f'<pre>{state} · {branch["tokens"]} tokens\n{escape(branch["raw"])}</pre>')
            if d:
                html.append('<details><summary>请求与候选</summary><pre>'+escape(json.dumps(d,indent=2))+'</pre></details>')
            text = escape(r['annotated_output'] if r['n_injections'] else r['output'])
            html.append('<pre>'+re.sub(r'(\[REPLAY [^\]]+\])',r'<mark>\1</mark>',text)+'</pre></article>')
        html.append('</section></details>')
    (OUT/'review.html').write_text('\n'.join(html)+'</html>')


def main():
    groups, samples = splits()
    base = read_base()
    rows = []
    for name in ('paired_full','pool45','joint45'):
        rows.extend(read(DATA/name/'records.jsonl'))
    for name in ('control','missing','ground','late','semantic','combo'):
        rows.extend(audit(name,base))
    arms, results = {}, {}
    for name, mode in ARMS.items():
        real = keyed([r for r in rows if r['condition']==mode or
                      (name=='B' and r['condition']=='replay_rebuild_all')])
        if name in ('E2','E4','S0','G+A') and real.keys()!=base.keys():
            raise ValueError('Incomplete historical run')
        arms[name] = {**base,**real}
        results[name] = stats(base, arms[name], mode)
        print(name,results[name]['correct'],results[name]['hits'],results[name]['harmed'])
    pairs = {f'{a} to {b}':compare(arms[a],arms[b]) for a,b in
             [('B','R2'),('B','E4'),('E4','C1'),('E4','C2'),('S1','S2'),('Q','R1'),('R1','R2'),('R1','D'),('R1','T'),('E4','F')]}
    (OUT/'summary.json').write_text(json.dumps(dict(results=results,pairs=pairs),indent=2))
    render(arms,results,samples)


if __name__ == '__main__':
    main()
