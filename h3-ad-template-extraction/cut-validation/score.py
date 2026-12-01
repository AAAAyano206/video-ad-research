"""Score frozen pixel predictions separately against editorial and visible shot transitions."""
import hashlib
import json
import subprocess
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from io import BytesIO

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
OUT = HERE / 'results'
TOL = 2


def load(path):
    return json.loads(path.read_text())


def matches(predictions, events):
    """Maximum one-to-one matching; prefer the closest unused event where possible."""
    mapping = {}
    def augment(i, seen):
        x = predictions[i]
        ranked = sorted(range(len(events)), key=lambda j: (max(events[j]['start']-x, x-events[j]['end'], 0), j))
        for j in ranked:
            d = max(events[j]['start']-x, x-events[j]['end'], 0)
            if d > TOL or j in seen:
                continue
            seen.add(j)
            if j not in mapping or augment(mapping[j], seen):
                mapping[j] = i
                return True
        return False
    for i in range(len(predictions)):
        augment(i, set())
    return {'hits':[[predictions[i],events[j]['start'],events[j]['end']] for j,i in sorted(mapping.items())],
            'extra':[p for i,p in enumerate(predictions) if i not in mapping.values()],
            'missed':[v for j,v in enumerate(events) if j not in mapping]}


def metric(rows, seconds):
    tp = sum(len(r['hits']) for r in rows)
    fp = sum(len(r['extra']) for r in rows)
    fn = sum(len(r['missed']) for r in rows)
    return dict(tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/(tp+fn) if tp+fn else None,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
                false_per_minute=fp/(seconds/60))


def font(size):
    for path in ['/System/Library/Fonts/STHeiti Medium.ttc','/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc']:
        if Path(path).exists():
            return ImageFont.truetype(path,size)
    raise ValueError('Chinese font required for report figure')


def screenshot(case, n):
    out = subprocess.check_output(['ffmpeg','-v','error','-nostdin','-i',str(ROOT / case['path']),
        '-vf',f'select=eq(n\\,{n}),scale=340:190:force_original_aspect_ratio=decrease,pad=340:190:(ow-iw)/2:(oh-ih)/2',
        '-frames:v','1','-c:v','png','-f','image2pipe','-'])
    return Image.open(BytesIO(out)).convert('RGB')


def figure(cases, labels, rows, scores):
    chosen=[]
    for case in sorted((c for c in cases if c['split']=='test' and c['editorial']),key=lambda x:x['name']):
        for n in case['editorial']:
            visually_marked=bool(matches([n],labels[case['id']]['events'])['hits'])
            chosen.append((visually_marked,case,n))
    # Prefer one source-defined join with a visible discontinuity and one without.
    visible=[x for x in chosen if x[0]]
    continuous=[x for x in chosen if not x[0]]
    examples=[visible[0],continuous[0]] if visible and continuous else chosen[:2]
    img=Image.new('RGB',(1480,610),'white')
    pen=ImageDraw.Draw(img)
    ink='#17394A'; teal='#006F73'
    pen.text((16,10),'制片拼接处，前后两帧能看出切换吗？',font=font(35),fill=ink)
    names={'river-36':'河堤母版 · 36 秒','slope-12':'山坡母版 · 12 秒','paint-18':'三镜模板 · 18 秒'}
    for k,(visible,case,n) in enumerate(examples):
        x=15+k*736
        pen.text((x,66),names[case['name']]+f'    帧 {n-1} → {n}',font=font(26),fill=ink)
        for j,m in enumerate((n-1,n)):
            img.paste(screenshot(case,m),(x+j*348,108))
        pen.text((x,312),'两侧画面有可见切换' if visible else '制作切点附近未标出可见切换',font=font(25),fill=teal)
        found=[]
        for method in ('baseline','candidate'):
            hits=rows[case['id']][method]['editorial']['hits']
            found.append('命中' if any(v[1]==n for v in hits) else '漏检')
        pen.text((x,350),'原直方图 '+found[0]+'    新检测器 '+found[1],font=font(22),fill=ink)
    pen.line((16,399,1460,399),fill='#A8B8BB',width=2)
    pen.text((16,410),'留出验证合计',font=font(26),fill=ink)
    for i,(title,key) in enumerate([('按制片记录','editorial'),('按可见切换','visible')]):
        y=465+i*52
        pen.text((16,y),title,font=font(24),fill=ink)
        for j,method in enumerate(('baseline','candidate')):
            v=scores['test'][key][method]
            method_name=('原直方图','新检测器')[j]
            pen.text((265+j*585,y),f"{method_name}  找到 {v['tp']}/{v['tp']+v['fn']} 个，额外报 {v['fp']} 个",font=font(24),fill=teal)
    img.save(OUT/'boundaries.jpg',quality=93)


def main():
    cases=load(HERE/'manifest.json')['cases']
    labels=load(OUT/'visual-labels.json')
    pred=load(OUT/'predictions.json')['cases']
    if set(pred)!=set(c['id'] for c in cases): raise ValueError('incomplete predictions')
    rows={}
    scores={}
    for c in cases:
        if c['split']=='paired-only': continue
        rows[c['id']]={}
        truth={'visible':labels[c['id']]['events'],
               'editorial':[{'start':n,'end':n,'type':'join'} for n in c['editorial']]}
        for m in ['baseline','candidate']:
            pp=pred[c['id']][m]
            if len(set(pp))!=len(pp) or any(not 0<n<c['frames'] for n in pp): raise ValueError('invalid predictions')
            rows[c['id']][m]={k:matches(pp,v) for k,v in truth.items()}
    for split in ['development','test']:
        group=[c for c in cases if c['split']==split]
        seconds=sum(c['frames']/24 for c in group)
        scores[split]={k:{m:metric([rows[c['id']][m][k] for c in group],seconds) for m in ['baseline','candidate']}
                       for k in ['visible','editorial']}
    tested=[c for c in cases if c['split']=='test']
    joins=sum(len(c['editorial']) for c in tested)
    visible_joins=sum(len(matches(c['editorial'],labels[c['id']]['events'])['hits']) for c in tested)
    base=next(c for c in cases if c['split']=='development')
    paired=next(c for c in cases if c['split']=='paired-only')
    paired_results={}
    for m in ['baseline','candidate']:
        a=pred[base['id']][m]; b=pred[paired['id']][m]
        paired_results[m]={'original':a,'blue':b,'matched':len(matches(b,[dict(start=n,end=n) for n in a])['hits'])}
    result=dict(tolerance_frames=TOL,held_timelines=len(tested),held_frames=sum(c['frames'] for c in tested),
                held_authored_joins=joins,held_joins_visually_annotated=visible_joins,
                independence=load(HERE/'manifest.json')['overlap'],scores=scores,paired_only=paired_results,
                assessment=rows,sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [HERE/'manifest.json',OUT/'visual-labels.json',OUT/'predictions.json']})
    (OUT/'score.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    figure(cases,labels,rows,scores)
    print(json.dumps({k:result[k] for k in ('held_timelines','held_frames','held_authored_joins','held_joins_visually_annotated','scores')},ensure_ascii=False))


if __name__=='__main__':
    main()
