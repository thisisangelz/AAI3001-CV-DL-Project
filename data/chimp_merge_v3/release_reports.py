"""Portable audits for the frozen recording split; no evaluation predictions."""
from __future__ import annotations
import base64
import collections
import csv
import html
import json
from pathlib import Path
from merge_core import json_text, sha_file
from split_policy import SPLITS, collect_metrics, component_inventory, validate_action_coverage


def rows(db, sql):
    cursor = db.execute(sql)
    return [dict(zip([d[0] for d in cursor.description], r)) for r in cursor]


def write_csv(path, records):
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(records)


def export_reports(db, output, config, lock):
    report=output/'reports'
    action=validate_action_coverage(db,config)
    write_csv(report/'action16_support.csv',action)
    missing=rows(db,"""SELECT v.video_uid,v.source_id,v.source_group,v.split,f.frame_index,
        i.instance_uid,i.track_uid,i.bbox_xyxy_json,t.native_eligible,t.motion_eligible,
        t.native_known_mask_json FROM instances i JOIN frames f USING(frame_uid)
        JOIN videos v USING(video_uid) JOIN targets t USING(instance_uid)
        WHERE i.deleted=0 AND i.native_labels_json='[]' ORDER BY i.instance_uid""")
    for r in missing:r['policy']='retain geometry/tracks; no action or motion supervision; do not infer labels'
    write_csv(report/'missing_actions.csv',missing)
    videos=rows(db,'SELECT * FROM videos ORDER BY video_uid')
    specs=[]
    for v in videos:
        extra=json.loads(v['extra_json'])
        specs.append({'video_uid':v['video_uid'],'source':v['source_id'],'group':v['source_group'],
                      'video_sha256':v['video_sha256'],'width':v['width'],'height':v['height'],**extra})
    related=json.loads((output/'inputs/related_videos.json').read_text())
    components,members,holdouts=component_inventory(specs,related)
    metrics=collect_metrics(db,specs,components,holdouts,config['required_action_classes'])
    assignments=lock['assignments']
    by_source=collections.defaultdict(set)
    for s in specs:
        c=components.find(s['group'])
        if c not in holdouts:by_source[s['source']].add(c)
    balance=[]
    for source,cs in sorted(by_source.items()):
        keys=sorted({k for c in cs for k in metrics[c]})
        for metric in ['independent_components']+keys:
            total=len(cs) if metric=='independent_components' else sum(metrics[c][metric] for c in sorted(cs))
            if total<=0:continue
            for split in SPLITS:
                value=sum((1 if metric=='independent_components' else metrics[c][metric]) for c in sorted(cs) if assignments[members[c][0]]==split)
                balance.append({'source':source,'metric':metric,'split':split,'value':value,'eligible_total':total,
                                'actual_fraction':value/total,'requested_fraction':config['split_ratios'][split],
                                'fraction_difference':value/total-config['split_ratios'][split]})
    write_csv(report/'split_balance.csv',balance)
    write_csv(report/'original_to_new_split.csv',rows(db,"""SELECT source_id,COALESCE(native_split,'unspecified') AS original_split,
        split AS new_split,COUNT(*) AS videos FROM videos GROUP BY source_id,native_split,split ORDER BY source_id,native_split,split"""))
    groups=rows(db,"""SELECT v.source_id,v.source_group,s.component_uid,s.split,s.basis,COUNT(*) AS videos,
        SUM(v.duration_seconds) AS duration_seconds FROM videos v JOIN split_assignments s USING(source_group)
        GROUP BY v.source_group ORDER BY v.source_id,v.source_group""")
    write_csv(report/'recording_groups.csv',groups)
    write_csv(report/'split_totals.csv',rows(db,"""SELECT v.split,COUNT(*) AS videos,COUNT(DISTINCT v.source_group) AS recording_groups,
        COUNT(DISTINCT s.component_uid) AS independent_components,SUM(v.duration_seconds) AS duration_seconds
        FROM videos v JOIN split_assignments s USING(source_group) GROUP BY v.split ORDER BY v.split"""))
    proxies=collections.Counter()
    for v in videos:
        p=json.loads(v['extra_json']).get('condition_proxies')
        if p:
            for field in ['appearance_proxy','brightness_proxy']:proxies[v['source_id'],v['split'],field,p[field]]+=1
    write_csv(report/'visual_condition_support.csv',[dict(zip(['source','split','measurement','value','videos'],[*k,n])) for k,n in sorted(proxies.items())])
    boundary_review(output,videos,assignments)
    return {'requested_ratios':config['split_ratios'],'reviewed_related_links':related['links'],'missing_action_instances':len(missing),
            'missing_actions_policy':'geometry retained, action/motion masked',
            'action16_coverage':action,'original_splits_used_for_assignment':False,
            'independent_components_per_source':{s:len(cs) for s,cs in sorted(by_source.items())},
            'holdout_videos':[v['video_uid'] for v in videos if v['split']=='holdout'],
            'split_scope':'unseen known parent recordings and reviewed PanAf viewpoints; no unseen individual/site claim',
            'balancing_scope':'action16 positives/positive recordings, source, volume, small boxes, multiple annotated animals, candidate empty frames, resolution and three-frame appearance/brightness proxies',
            'unmeasured_conditions':'occlusion, camera motion, weather, precise day/night/infrared and unrecorded events are not certified',
            'evaluation_policy':'fresh training; fit statistics/augmentations/class weights on train only; tune on validation; freeze test before model experiments; report per-source and macro action16 metrics with recording-level uncertainty',
            'review_boundary_report':'reports/split_boundary_review.html'}


def boundary_review(output,videos,assignments):
    groups=collections.defaultdict(list)
    for v in videos:groups[v['source_group']].append(v)
    records=[]
    for group,vs in sorted(groups.items()):
        available=[v for v in vs if json.loads(v['extra_json']).get('condition_proxies',{}).get('preview_25')]
        if not available:continue # Synthetic fixtures intentionally lack decodable pixels.
        v=available[0];p=json.loads(v['extra_json'])['condition_proxies']
        records.append({'group':group,'source':v['source_id'],'split':assignments[group],
                        'videos':len(vs),'video':v['native_video_id'],
                        'images':['data:image/jpeg;base64,'+base64.b64encode((output/'inputs'/p[k]).read_bytes()).decode('ascii')
                                  for k in ('preview_25','preview_75')]})
    payload=json.dumps(records,ensure_ascii=True).replace('<','\\u003c')
    text='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Chimp Merge v3 â€” split boundary review</title><style>
body{font:16px system-ui,sans-serif;margin:24px;background:#f3f5f3;color:#17322b}h1{font-size:27px}p{max-width:1100px;line-height:1.5}
.controls{display:flex;gap:16px;flex-wrap:wrap;margin:20px 0}select{font:inherit;padding:10px;max-width:100%}.compare{display:grid;grid-template-columns:1fr 1fr;gap:20px}.card{background:white;padding:16px;border-radius:10px;min-width:0}img{width:100%;height:auto;display:block;margin:10px 0}.tag{font-weight:700;color:#156953}.test{color:#a64827}.validation{color:#6441a4}.holdout{color:#666}h2{font-size:17px;overflow-wrap:anywhere}button{font:inherit;padding:10px;cursor:pointer}#status{font-weight:bold}@media(max-width:850px){.compare{grid-template-columns:1fr}}</style>
<h1>Review the recording split boundaries</h1><p>Choose two groups to compare their backgrounds at 25% and 75% of one representative video. All reviewed PanAf merges and conservative split blocks stay intact. This page supports an additional boundary check; representative frames cannot certify every clip or rule out all unknown shared events.</p>
<p>Look for the same camera position and broadly the same direction in <strong>different splits</strong>. Ignore chimp identity and recording day. If you find a missed link, record both group IDs, add a reviewed relationship, and create a separately versioned split before training. Do not edit generated CSVs or repeatedly adjust test composition after model results.</p>
<div class="controls"><label>Source <select id="source"><option value="">All sources</option><option>chimpact</option><option>chimpbehave</option><option>panaf500_chimp</option></select></label><button id="next">Next right-hand group</button></div>
<p id="status"></p><div class="compare"><section class="card"><select id="left"></select><div id="a"></div></section><section class="card"><select id="right"></select><div id="b"></div></section></div>
<script>const data=DATA;const $=id=>document.getElementById(id);let shown=[];
function draw(id,target){const r=shown[$(id).selectedIndex];const box=$(target);box.replaceChildren();if(!r)return;let h=document.createElement('h2');h.textContent=r.group;box.append(h);let p=document.createElement('p');p.className='tag '+r.split;p.textContent=r.split+' Â· '+r.videos+' videos Â· representative '+r.video;box.append(p);r.images.forEach((src,i)=>{let im=document.createElement('img');im.src=src;im.alt=r.group+' at '+(i?75:25)+' percent';box.append(im)})}
function refresh(){draw('left','a');draw('right','b');const a=shown[$('left').selectedIndex],b=shown[$('right').selectedIndex];$('status').textContent=a&&b?(a.split===b.split?'Same split: these groups cannot leak across this boundary.':'Different splits: check for a shared viewpoint.'):'No representative previews available.'}
function populate(){shown=data.filter(r=>!$('source').value||r.source===$('source').value);['left','right'].forEach(id=>{$(id).replaceChildren();shown.forEach(r=>{let o=document.createElement('option');o.textContent=r.split+' | '+r.group;$(id).append(o)})});$('right').selectedIndex=Math.min(1,shown.length-1);refresh()}
$('source').onchange=populate;$('left').onchange=refresh;$('right').onchange=refresh;$('next').onclick=()=>{if(shown.length)$('right').selectedIndex=($('right').selectedIndex+1)%shown.length;refresh()};populate();</script></html>'''.replace('DATA',payload)
    (output/'reports/split_boundary_review.html').write_text(text,encoding='utf-8',newline='\n')


LOADED_CODE_SHA256=sha_file(Path(__file__))
