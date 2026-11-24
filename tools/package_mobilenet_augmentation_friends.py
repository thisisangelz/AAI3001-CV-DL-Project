"""Create reviewed friend presets; never starts training or replaces a package."""
from pathlib import Path
import hashlib
import json
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'notebooks'))
from video_pipeline import mobilenet_augmentation as aug


def main():
    audit=ROOT/'notebooks/work/mobilenet_augmentation_artifacts/friend_audit_v2'
    review=aug.read(audit/'review.json')
    assert review['dependencies']==aug.dependencies(), 'Code changed since preview review'
    assert review['settings']==aug.DEFAULTS
    assert all(review['reviewed'][arm] for arm in ('obstruction','lighting'))
    package=aug.make_share_package(ROOT,ROOT/'notebooks/work/mobilenet_augmentation_shared',
        ROOT/'notebooks/work/mobilenet_augmentation_share_v2')
    notebook=json.loads((package/'mobilenet_augmentation.ipynb').read_text(encoding='utf-8'))
    for filename,arm in [('friend1_obstruction.ipynb','obstruction'),('friend2_lighting.ipynb','lighting')]:
        preset=json.loads(json.dumps(notebook))
        for c in preset['cells']:
            text=''.join(c['source'])
            if text.startswith("EXPERIMENT='obstruction'"):
                text=text.replace("EXPERIMENT='obstruction'",f"EXPERIMENT='{arm}'",1)
                text=text.replace('RUN_FULL_EXPERIMENT=False','RUN_FULL_EXPERIMENT=True',1)
                text=text.replace('PREVIEWS_REVIEWED=False','PREVIEWS_REVIEWED=True',1)
                c['source']=text.splitlines(True); c['id']=hashlib.sha256(text.encode()).hexdigest()[:12]
            if c['cell_type']=='code': c['execution_count']=None; c['outputs']=[]
        intro=''.join(preset['cells'][0]['source'])
        intro=intro.split('Training is OFF by default.')[0]
        intro+=('Full training is ENABLED in this friend preset. Representative previews were checked before packaging. '
            'Set the image path if needed, select the working CUDA kernel and use Run All. '
            'Keep the output folder and the same settings for automatic resume. See START_HERE.txt for instructions.\n')
        preset['cells'][0]['source']=intro.splitlines(True)
        preset['cells'][0]['source'].insert(0,
            f'**Friend preset: `{arm}`. Full training is enabled. Representative previews were reviewed before packaging; use the START_HERE guide.**\n\n')
        (package/filename).write_text(json.dumps(preset,indent=1,ensure_ascii=False)+'\n',encoding='utf-8')
    proof=package/'reviewed_previews'; proof.mkdir()
    shutil.copy2(audit/'review.json',proof/'review.json')
    for arm in ('obstruction','lighting'):
        for name in ('augmentation_preview.png','preview_metadata.csv'):
            shutil.copy2(audit/arm/name,proof/f'{arm}_{name}')
    archive=shutil.make_archive(str(package),'zip',root_dir=package.parent,base_dir=package.name)
    print('PACKAGE',package,flush=True); print('ZIP',archive,flush=True)


if __name__=='__main__': main()
