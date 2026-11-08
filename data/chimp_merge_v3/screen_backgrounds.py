"""Background-only feature screen of already-reviewed PanAf group representatives."""
import argparse
import numpy as np
import sys,pathlib,json,csv,sqlite3,concurrent.futures,base64,html
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--workspace',type=pathlib.Path,default=pathlib.Path(__file__).resolve().parent)
parser.add_argument('--opencv-path',type=pathlib.Path)
parser.add_argument('--build-id',help='Optional prior candidate build ID to reproduce the pre-review screen')
args=parser.parse_args()
if args.opencv_path:sys.path.insert(0,str(args.opencv_path.resolve()))
import cv2
cv2.setNumThreads(1)
ws=args.workspace.resolve()
out=ws/'builds'/args.build_id if args.build_id else ws/json.loads((ws/'CURRENT.json').read_text())['relative_build_path']
conditions={r['video_uid']:r for r in csv.DictReader((ws/'inputs/video_conditions.csv').open())}
group_rows=list(csv.DictReader((ws/'inputs/panaf_recording_groups.csv').open()))
groups={r['viewpoint_group_id']:r for r in group_rows if r['split_eligibility']=='ELIGIBLE'}
lock=json.loads((out/'split_manifest.json').read_text());reps=[]
with sqlite3.connect((out/'manifest.sqlite').as_uri()+'?mode=ro',uri=True) as db:
    component_by_group=dict(db.execute('SELECT source_group,component_uid FROM split_assignments'))
    for gid,g in sorted(groups.items()):
        uid='panaf500_chimp/'+g['reference_video_id'];p=conditions[uid];fr=json.loads(p['sample_frame_indices_json'])
        width,height=db.execute('SELECT width,height FROM videos WHERE video_uid=?',(uid,)).fetchone()
        features=[];assets=[]
        for key,index in zip(('preview_25','preview_75'),(fr[0],fr[2])):
            asset=ws/'inputs'/p[key];im=cv2.imread(str(asset));h,w=im.shape[:2];mask=np.full((h,w),255,np.uint8)
            for (box,) in db.execute('''SELECT i.bbox_xyxy_json FROM instances i JOIN frames f USING(frame_uid)
                WHERE f.video_uid=? AND f.frame_index=? AND i.deleted=0 AND i.bbox_valid=1''',(uid,index)):
                x1,y1,x2,y2=json.loads(box);px=.10*(x2-x1);py=.10*(y2-y1)
                cv2.rectangle(mask,(max(0,int((x1-px)*w/width)),max(0,int((y1-py)*h/height))),
                    (min(w-1,int((x2+px)*w/width)),min(h-1,int((y2+py)*h/height))),0,-1)
            k,d=cv2.SIFT_create(nfeatures=800).detectAndCompute(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),mask)
            features.append((np.float32([x.pt for x in k]),d,w*h));assets.append(asset)
        reps.append({'group':gid,'uid':uid,'block':component_by_group['panaf500_chimp/'+gid],
                     'split':lock['assignments']['panaf500_chimp/'+gid],'features':features,'assets':assets})
def match(a,b):
    pa,da,area_a=a;pb,db,area_b=b
    if da is None or db is None or len(db)<2:return None
    good=[x for x,y in cv2.BFMatcher().knnMatch(da,db,k=2) if x.distance<.70*y.distance]
    if len(good)<12:return None
    sa=np.float32([pa[x.queryIdx] for x in good]);sb=np.float32([pb[x.trainIdx] for x in good])
    matrix,mask=cv2.findHomography(sa,sb,cv2.RANSAC,3)
    if mask is None:return None
    keep=mask.ravel().astype(bool);n=int(keep.sum())
    coverage=min(cv2.contourArea(cv2.convexHull(sa[keep]))/area_a,cv2.contourArea(cv2.convexHull(sb[keep]))/area_b) if n>=3 else 0
    return {'inliers':n,'ratio_matches':len(good),'coverage':round(coverage,4),'inlier_fraction':round(n/len(good),4)}
def one(pair):
    i,j=pair;a,b=reps[i],reps[j]
    first=match(a['features'][0],b['features'][0])
    if not first or first['inliers']<12 or first['coverage']<.05 or first['inlier_fraction']<.4:return None
    second=match(a['features'][1],b['features'][1])
    if not second or second['inliers']<12 or second['coverage']<.05 or second['inlier_fraction']<.4:return None
    return {'left':a['group'],'right':b['group'],'left_video':a['uid'],'right_video':b['uid'],
            'left_split':a['split'],'right_split':b['split'],'cross_split':a['split']!=b['split'],
            'first':first,'second':second,'score':min(first['inliers'],second['inliers'])}
pairs=[(i,j) for i in range(len(reps)) for j in range(i+1,len(reps)) if reps[i]['block']!=reps[j]['block']]
results=[]
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    for i,r in enumerate(pool.map(one,pairs),1):
        if r:results.append(r)
        if i%1000==0:print(f'Background pairs {i}/{len(pairs)}; candidates {len(results)}',flush=True)
results.sort(key=lambda r:(not r['cross_split'],-r['score'],r['left'],r['right']))
audit=ws/'reviews';audit.mkdir(exist_ok=True)
doc={'method':'SIFT on representative 25% and 75% frames; native chimp boxes enlarged 10% masked out; ratio .70, RANSAC 3px; both frames >=12 inliers, >=5% image hull area, >=40% inlier fraction',
     'scope':'candidate links only; background feature overlap is not automatic same-position/direction confirmation',
     'pairs_screened':len(pairs),'candidates':results,'frozen_build_id':out.name}
(audit/'background_boundary_candidates.json').write_text(json.dumps(doc,indent=2)+'\n',encoding='utf-8')
by_group={r['group']:r for r in reps}
parts=['<!doctype html><html lang="en"><meta charset="utf-8"><title>PanAf group boundary candidates</title><style>body{font:16px system-ui;margin:24px;background:#f3f5f3}article{background:white;padding:16px;margin:24px 0}section{display:grid;grid-template-columns:1fr 1fr;gap:20px}img{width:100%;display:block;margin:8px 0}h2,h3{overflow-wrap:anywhere}@media(max-width:800px){section{grid-template-columns:1fr}}</style><h1>PanAf background links to review</h1><p>Candidate overlap across existing groups. Chimps were masked out before feature matching. These candidates need human judgment; the exact recording groups have not been changed. Same-split candidates do not leak in the frozen assignment. Different splits need resolution before training. Two frames per representative are shown below.</p>']
for i,r in enumerate(results,1):
    parts.append(f'<article id="case-{i}"><h2>Case {i}: {html.escape(r["left"])} / {html.escape(r["right"])} â€” '+('DIFFERENT SPLITS' if r['cross_split'] else 'same split')+'</h2><p>'+html.escape(json.dumps({'first':r['first'],'second':r['second']}))+'</p><section>')
    for g in (r['left'],r['right']):
        a=by_group[g];parts.append('<div><h3>'+html.escape(g+' | '+a['split']+' | '+a['uid'])+'</h3>')
        for asset in a['assets']:parts.append('<img src="data:image/jpeg;base64,'+base64.b64encode(asset.read_bytes()).decode()+'">')
        parts.append('</div>')
    parts.append('</section></article>')
(audit/'background_boundary_candidates.html').write_text(''.join(parts)+'</html>',encoding='utf-8')
print(json.dumps({'pairs_screened':len(pairs),'candidates':len(results),'cross_split_candidates':sum(r['cross_split'] for r in results),'groups':[(r['left'],r['right']) for r in results]},indent=2),flush=True)
