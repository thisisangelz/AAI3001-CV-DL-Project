"""Derive reproducible visual-condition proxies and recording preview assets.

This is a separate preparation command; the master builder remains standard
library only. Proxies describe three sampled images, not verified day/night or
occlusion labels. Decoded source media and raw annotations are never modified.
"""
from __future__ import annotations
import argparse,collections,concurrent.futures,csv,json,pathlib,sys
import numpy as np
from PIL import Image, __version__ as pillow_version
from merge_core import discover,video_timing,sha_file,sha_bytes,json_text
from split_policy import apply_panaf_groups


def run():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=pathlib.Path,default=pathlib.Path(__file__).resolve().parents[1])
    parser.add_argument('--opencv-path',type=pathlib.Path)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    if args.opencv_path:sys.path.insert(0,str(args.opencv_path.resolve()))
    import cv2
    cv2.setNumThreads(1)
    root=args.data_root.resolve();workspace=pathlib.Path(__file__).resolve().parent
    specs,_,_=discover(root);grouping=apply_panaf_groups(specs,workspace)
    representatives={}
    for s in specs:
        representatives.setdefault(s['group'],s['video_uid'])
        if s.get('group_reference_video_id')==s['video_id']:representatives[s['group']]=s['video_uid']
    chosen=set(representatives.values());asset_dir=workspace/'inputs/review_assets';asset_dir.mkdir(parents=True,exist_ok=True)
    def one(s):
        meta=video_timing(s['media']);wanted=[round((meta['frame_count']-1)*x) for x in (.25,.5,.75)]
        cap=cv2.VideoCapture(str(s['media']))
        if not cap.isOpened():raise RuntimeError('Cannot decode '+s['video_uid'])
        lumas=[];sats=[];gray=[];previews={}
        try:
            for j,index in enumerate(wanted):
                cap.set(cv2.CAP_PROP_POS_FRAMES,index);ok,im=cap.read()
                if not ok:raise RuntimeError(f'Cannot decode {s["video_uid"]} frame {index}')
                actual=round(cap.get(cv2.CAP_PROP_POS_FRAMES))-1
                if actual!=index:raise RuntimeError(f'Decoder frame-position mismatch {s["video_uid"]}: {actual}!={index}')
                small=cv2.resize(im,(160,90),interpolation=cv2.INTER_AREA)
                hsv=cv2.cvtColor(small,cv2.COLOR_BGR2HSV)
                lumas.append(float(cv2.cvtColor(small,cv2.COLOR_BGR2GRAY).mean()))
                sats.append(float(hsv[:,:,1].mean()));gray.append(float((hsv[:,:,1]<12).mean()))
                if s['video_uid'] in chosen and j in (0,2):
                    image=Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB));image.thumbnail((480,360))
                    filename=sha_bytes(s['video_uid'].encode())[:20]+('_25.jpg' if j==0 else '_75.jpg')
                    image.save(asset_dir/filename,quality=85)
                    previews['preview_25' if j==0 else 'preview_75']='review_assets/'+filename
        finally:cap.release()
        monochrome=[fraction>.97 and saturation<5 for fraction,saturation in zip(gray,sats)]
        mean=sum(lumas)/3
        return {'video_uid':s['video_uid'],'video_sha256':sha_file(s['media']),
                'sample_frame_indices_json':json_text(wanted),'mean_luma':round(mean,6),
                'mean_saturation':round(sum(sats)/3,6),
                'appearance_proxy':'monochrome' if all(monochrome) else 'mixed' if any(monochrome) else 'color',
                'brightness_proxy':'dark' if mean<55 else 'bright' if mean>190 else 'mid',
                'preview_25':previews.get('preview_25',''),'preview_75':previews.get('preview_75','')}
    records=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i,row in enumerate(pool.map(one,specs),1):
            records.append(row)
            if i%100==0:print(f'Decoded condition samples {i}/{len(specs)}',flush=True)
    out=workspace/'inputs/video_conditions.csv'
    with out.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n');writer.writeheader();writer.writerows(records)
    provenance={'schema_version':1,'method':'three_uncropped_source_frames_at_25_50_75_percent',
                'frame_indices':'round((frame_count-1)*fraction); zero based; decoder position verified',
                'proxy_scope':'Brightness and monochrome proxies, not human-verified day/night/infrared labels',
                'thresholds':{'dark_luma_below':55,'bright_luma_above':190,'monochrome_mean_saturation_below':5,'monochrome_fraction_saturation_below12_above':.97},
                'versions':{'opencv':cv2.__version__,'numpy':np.__version__,'pillow':pillow_version},
                'derivation_code_sha256':sha_file(pathlib.Path(__file__)),
                'videos':len(records),'representative_recording_groups':len(chosen),'panaf_grouping':grouping,
                'csv_sha256':sha_file(out),
                'preview_assets':{p.name:sha_file(p) for p in sorted(asset_dir.glob('*.jpg'))}}
    (workspace/'inputs/video_conditions_provenance.json').write_text(json.dumps(provenance,sort_keys=True,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in provenance.items() if k not in ('preview_assets',)},indent=2))


if __name__=='__main__':run()
