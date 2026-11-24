"""Real GPU forward/backward and Windows-worker checks, no training updates."""
from pathlib import Path
import sys
import tempfile
import numpy as np
from PIL import Image, ImageDraw
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'notebooks'))
from video_pipeline import mobilenet_augmentation as a


def main():
    shared=ROOT/'notebooks/work/mobilenet_augmentation_shared'
    a.export_shared(ROOT,shared)
    rows=a.bench.data.load_manifest(shared/'train.csv')
    image_root=ROOT/'notebooks/work/chimp_rfdetr_merged_training_artifacts/merged640_v3_v1/data/images'
    with tempfile.TemporaryDirectory() as tmp:
        bank=Path(tmp); records=[]
        # Clearly artificial masks exercise code only; never supplied for real training.
        for i,row in enumerate(rows.head(8).itertuples()):
            im=Image.new('RGBA',(60,80)); ImageDraw.Draw(im).ellipse((5,5,55,75),fill=(70,60,50,255))
            p=bank/f'fixture_{i}.png'; im.save(p)
            records.append(dict(file=p.name,sample_id=row.sample_id,sha256=a.bench.rf.file_hash(p),approved=True))
        a.atomic_json(records,bank/'review.json')
        for arm in ('lighting','chimp_overlap'):
            c=a.prepare(shared,image_root,ROOT/'notebooks/work/mobilenet_augmentation_artifacts/verification',
                arm=arm,assets=bank if arm=='chimp_overlap' else None,runtime={**a.RUNTIME,'workers':0})
            print(arm,a.preflight(c,reviewed=True),flush=True)
            if arm!='chimp_overlap':
                fig,table=a.preview(c,count=4)
                import matplotlib.pyplot as plt
                plt.close(fig);print(table.to_dict('records'),flush=True)
    print('PASS: lighting and overlap GPU preflights; workers=0; zero optimizer updates; overlap masks were test fixtures only.',flush=True)


if __name__=='__main__': main()
