"""Read-only, three-panel browsing of a merged SQLite release and saved detections."""
from __future__ import annotations

import html
import json
from pathlib import Path
import sqlite3

import ipywidgets as W

from . import viewer as api


class MergedVideoReview:
    """GT/model/model panels at the same original frame; never run inference.

    prediction_files maps display names to JSON {records: [...]} caches. Defaults
    are discovered from the frozen comparison, and used only with its v3 build.
    Explicit custom caches are opt-in and must use original-pixel coordinates.
    """
    def __init__(self, project_root, *, merged_root='data/chimp_merge_v3',
                 prediction_files=None, allow_test=False, display_width=1200):
        self.root = Path(project_root).resolve()
        self.merged = (self.root / merged_root).resolve()
        current = json.loads((self.merged/'CURRENT.json').read_text('utf-8'))
        self.build = self.merged/current['relative_build_path']
        self.connection = sqlite3.connect((self.build/'manifest.sqlite').as_uri()+'?mode=ro',uri=True)
        self.connection.row_factory = sqlite3.Row
        self.videos = [dict(r) for r in self.connection.execute(
            'select video_uid,native_video_id,source_id,relative_path,split,source_group,width,height,frame_count '
            'from videos order by split,source_id,native_video_id')]
        for video in self.videos:
            if video['split']=='validation':video['split']='val'
        self.files, self.validation_only = self._discover() if prediction_files is None else (
            {k:Path(v) for k,v in prediction_files.items()},False)
        self.width = max(600,int(display_width));self.players=[];self._loaded={};self._closed=False
        self._changing=False
        self.test = W.Checkbox(value=allow_test,description='Include test videos (final evaluation)',indent=False)
        self.split = W.Dropdown(description='Split',options=['all','train','val'],value='val')
        self.search = W.Text(description='Find video',placeholder='Filename, source or recording group',continuous_update=False)
        self.select = W.Dropdown(description='Video',layout=W.Layout(width='100%'))
        self.info=W.HTML();self.notice=W.HTML();self.panel=W.HBox();self.transport=W.VBox()
        self.ui=W.VBox([W.HBox([self.split,self.test]),self.search,self.select,self.info,
                       self.notice,self.transport,self.panel])
        self.split.observe(self._filter,names='value');self.search.observe(self._filter,names='value')
        self.test.observe(self._filter,names='value');self.select.observe(self._open,names='value')
        self._filter()

    def _discover(self):
        analysis=self.root/'notebooks/work/detector_model_comparison_artifacts/seven_models_512_v1/compatible_analysis_v1/78fe7681766b'
        report=analysis/'difficult_video_cases_v2/provenance.json'
        comparison=analysis/'comparison_provenance.json'
        files={}
        # Automatic cache attachment is limited to the exact release evaluated.
        expected='c94a42ccc5d176c515e19327656287bc67e18b180f907108293194b1188efa6d'
        if self.build.name != expected:return files,True
        if comparison.is_file():
            payload=json.loads(comparison.read_text('utf-8'))
            for key,path in payload['sources'].items():
                candidate=Path(path)/'validation_predictions.json'
                if candidate.is_file():files[key]=candidate
        if report.is_file():
            payload=json.loads(report.read_text('utf-8'))
            for key,value in payload['cache_sources'].items():files[key]=Path(value['path'])
        return files,True

    def _filter(self, change=None):
        if self._closed or self._changing:return
        self._changing=True
        try:
            splits=sorted({r['split'] for r in self.videos if r['split'] and (self.test.value or r['split']!='test')})
            previous=self.split.value
            if list(self.split.options)!=['all']+splits:
                self.split.options=['all']+splits
                self.split.value=previous if previous in self.split.options else 'all'
            query=self.search.value.strip().lower()
            rows=[r for r in self.videos if (self.test.value or r['split']!='test')
                  and (self.split.value=='all' or r['split']==self.split.value)
                  and query in (r['video_uid']+' '+r['source_group']).lower()]
            previous_video=self.select.value
            self.select.options=[(f"[{r['split']}] {r['video_uid']}",r['video_uid']) for r in rows]
            self.select.value=previous_video if previous_video in {r['video_uid'] for r in rows} else rows[0]['video_uid'] if rows else None
        finally:self._changing=False
        self._open()

    def _frames(self, video):
        labels={}
        for r in self.connection.execute(
            'select f.frame_index,f.annotation_scope,f.explicit_empty,f.coverage_quarantined,'
            'i.bbox_xyxy_json from frames f left join instances i on i.frame_uid=f.frame_uid '
            'and i.deleted=0 and i.bbox_valid=1 where f.video_uid=? order by f.frame_index,i.instance_uid',
            (video['video_uid'],)):
            entry=labels.setdefault(r['frame_index'],dict(boxes=[],scope=r['annotation_scope'],
                empty=r['explicit_empty'],quarantined=r['coverage_quarantined']))
            if r['bbox_xyxy_json']:entry['boxes'].append(json.loads(r['bbox_xyxy_json']))
        rows=[]
        for f in range(video['frame_count']):
            entry=labels.get(f)
            boxes=(entry['boxes'] if entry and entry['boxes'] else []
                   if entry and entry['empty'] and not entry['quarantined'] else None)
            rows.append(dict(video_id=video['video_uid'],centre_frame=f,
                video_path=str(self.root/'data'/video['relative_path']),width=video['width'],
                height=video['height'],split=video['split'],gt_boxes=boxes))
        return rows,labels

    def _records(self, name):
        video=self.video
        if self.validation_only and video['split']!='val':return [],'No saved validation predictions for this split.'
        if name in self._loaded:return self._loaded[name]
        path=self.files[name]
        try:
            payload=json.loads(path.read_text('utf-8'))
            records=payload['records'] if isinstance(payload,dict) else payload
            selected=[r for r in records if r.get('video_id',r.get('video_uid'))==video['video_uid']]
            seen=set()
            for r in selected:
                f=int(r.get('centre_frame',r.get('frame')))
                if f in seen or not 0<=f<video['frame_count']:raise ValueError('Duplicate/out-of-range prediction frame')
                seen.add(f)
                if int(r.get('width',video['width']))!=video['width'] or int(r.get('height',video['height']))!=video['height']:
                    raise ValueError('Prediction/video dimensions differ')
            status=f'{len(selected)} processed frames' if selected else 'No cached predictions for this video.'
            result=selected,status
        except Exception as exc:result=[],f'Cache unavailable: {type(exc).__name__}: {exc}'
        self._loaded[name]=result
        return result

    def _close_players(self):
        def dispose(widget,seen):
            if id(widget) in seen:return
            seen.add(id(widget))
            for child in getattr(widget,'children',()):dispose(child,seen)
            widget.close()
        for player in self.players:
            player.close()
            dispose(player.ui,set())
        self.players=[]

    def _open(self, change=None):
        if self._closed or self._changing:return
        self._close_players();self._loaded={};self.panel.children=();self.transport.children=()
        if not self.select.value:
            self.info.value='No videos match these filters.';return
        self.video=next(r for r in self.videos if r['video_uid']==self.select.value)
        video=self.video
        try:
            rows,labels=self._frames(video)
            self.dataset=api.dataset_from_manifest(rows,class_names={0:'chimpanzee'})
            scopes=sorted({r['scope'] for r in labels.values()})
            self.info.value=(f"<b>Split: {html.escape(str(video['split'])).upper()} | {html.escape(video['video_uid'])}</b><br>"
                f"Recording: {html.escape(video['source_group'])} | {len(labels)} native annotation-frame entries / "
                f"{video['frame_count']} source frames | Scope: {html.escape(', '.join(scopes))}<br>"
                'Boxes are native merged GT, not a completeness/alignment certificate. Focal-only labels omit other animals. '
                'Missing labels and predictions stay unavailable; no interpolation or automatic inference. '
                + ('<b>TEST: use for final reporting; repeated model-development review compromises an untouched test.</b>'
                   if video['split']=='test' else ''))
            options=[('Ground truth','ground_truth'),('Raw video','raw')]+[(k,k) for k in self.files]
            preferred=[k for k in ('fasterrcnn_mobile','rfdetr_small') if k in self.files]
            preferred+= [k for k in self.files if k not in preferred]
            initial=['ground_truth']+preferred[:2]
            while len(initial)<3:initial.append('raw')
            panels=[];self.dropdowns=[];self.scores=[]
            for i,name in enumerate(initial):
                player=api.compare_video(dataset=self.dataset,sources={},video_id=video['video_uid'],
                    left='ground_truth',right='raw',single_panel=True,display_width=self.width//3,
                    confidence=.5,hold_max=0,output_dir=self.root/'notebooks/work/merged_video_review_exports')
                player.configure(show_ids=False,show_actions=False,diagnostic_overlay=False,navigation='Either')
                self.players.append(player)
                dropdown=W.Dropdown(options=options,value=name,layout=W.Layout(width='100%'))
                score=W.FloatSlider(value=.5,min=0,max=1,step=.01,description='Confidence',continuous_update=False)
                status=W.HTML()
                dropdown.observe(lambda change,index=i,s=status:self._choose(index,change['new'],s),names='value')
                score.observe(lambda change,index=i:self._confidence_changed(index,change['new']),names='value')
                self.dropdowns.append(dropdown);self.scores.append(score)
                panels.append(W.VBox([dropdown,score,status,player.image],layout=W.Layout(width='33.3%')))
                self._choose(i,name,status)
            master=self.players[0]
            master.controls['frame'].observe(self._sync,names='value')
            pause_button=W.Button(description='Pause')
            pause_button.on_click(lambda _:self.pause())
            self.pause_button=pause_button
            self.transport.children=(W.HBox([master.play_button,pause_button,master.controls['speed'],master.controls['play_step']]),master.controls['frame'])
            self.panel.children=tuple(panels)
            self.notice.value='Panels share one decoded source frame. Playback previews up to 8 updates/s; intermediate frames may be skipped during playback. Exact steps/jumps remain available. Model/confidence changes pause playback. Cached outputs may cover only part of the video.'
        except Exception as exc:
            self._close_players()
            self.info.value=f'Unable to open video: {html.escape(str(exc))}'

    def _choose(self,index,name,status):
        self.pause()
        player=self.players[index]
        self.scores[index].disabled=name in {'ground_truth','raw'}
        if name not in {'ground_truth','raw'}:
            records,message=self._records(name)
            try:
                player.sources[name]=api.prediction_source_from_records(records,name=name,kind='detector',
                    class_names={0:'chimpanzee'},metadata={'cache_path':str(self.files[name])})
            except Exception as exc:
                message='Invalid cache: '+str(exc)
                player.sources[name]=api.prediction_source_from_records([],name=name)
            player._validate_sources()
            player._coverage[name,self.video['video_uid']]=player.sources[name].coverage(self.video['video_uid'])
            player._diagnostics_cache.clear()
            # configure validates the menu's known source names.
            for key in ('left','right'):
                player.controls[key].options=[('Ground truth','ground_truth'),('Raw video','raw')]+[(k,k) for k in player.sources if k!='ground_truth']
            status.value=html.escape(message)
        else:status.value='Native GT boxes where available.' if name=='ground_truth' else 'Original pixels.'
        player.configure(left=name,right=name)
        if len(self.players)>1:player.seek(self.players[0].frame)

    def _sync(self,change):
        master=self.players[0];frame=int(change['new'])
        for player in self.players[1:]:
            # Same dataset/video/geometry: render each overlay on the master's
            # decoded original pixels instead of seeking three video decoders.
            if master._decoded_frame==frame and master._image is not None:
                player._image=master._image;player._decoded_frame=frame
            player.seek(frame)

    def pause(self):
        for player in self.players:player.pause()

    def _confidence_changed(self,index,value):
        self.pause()
        self.players[index].configure(confidence=value)

    def close(self):
        if self._closed:return
        self._closed=True;self._close_players();self.connection.close();self.ui.close()
        if hasattr(self,'jump_controls'):self.jump_controls.close()


def add_navigation(review):
    """Return jump controls for an existing three-panel viewer, including live instances.

    Reads the current video, panel source and confidence at click time. Does not
    run inference. FP/FN use exact GT/prediction coverage and full-scene candidate
    labels only; focal-only or quarantined rows are excluded from error searches.
    """
    old=getattr(review,'jump_controls',None)
    if old is not None:old.close()
    panel=W.Dropdown(description='Error model',options=[('Panel 2',1),('Panel 3',2),('Panel 1',0)],value=1)
    boxes_only=W.Checkbox(description='Labelled: require a GT box',value=True,indent=False)
    iou=W.FloatSlider(description='Match IoU',value=.5,min=.05,max=.95,step=.05,continuous_update=False)
    message=W.HTML()

    def jump(kind):
        if review._closed or not review.players:
            message.value='Open a video in the three-panel viewer first.';return None
        for player in review.players:player.pause()
        master=review.players[0];video=master.video_id;current=master.frame
        gt=review.dataset.ground_truth
        frames={f for v,f in gt.frames if v==video and f>current}
        if kind=='labelled':
            if boxes_only.value:frames={f for f in frames if gt.frames[video,f]}
        else:
            index=panel.value
            player=review.players[index];source_name=review.dropdowns[index].value
            if source_name in {'raw','ground_truth'} or source_name not in player.sources:
                message.value='Choose a detector in the selected error-model panel.';return None
            source=player.sources[source_name]
            if not source.coverage(video):
                message.value='This model has no saved predictions for the selected video.';return None
            coverage={r['frame_index']:r for r in review.connection.execute(
                'select frame_index,annotation_scope,coverage_quarantined from frames where video_uid=?',(video,))}
            eligible={f for f,r in coverage.items() if r['annotation_scope'].startswith('full_scene')
                      and not r['coverage_quarantined']}
            if not eligible:
                message.value='FP/FN jumps need full-scene GT candidates; focal-only/quarantined labels are excluded. Labelled-frame jumps still work.'
                return None
            frames &= set(source.coverage(video)) & eligible
            player.configure(iou=iou.value)
        for frame in sorted(frames):
            if kind!='labelled':
                diagnostic=player.diagnostics(source_name,frame=frame)
                if not diagnostic['available'] or diagnostic[kind]==0:continue
            master.seek(frame)
            if kind=='labelled':
                detail=f'{len(gt.frames[video,frame])} native GT boxes'
            else:
                detail=(f'{html.escape(source_name)}: TP={diagnostic["TP"]}, FP={diagnostic["FP"]}, '
                        f'FN={diagnostic["FN"]}; confidence ≥{player.controls["confidence"].value:.2f}, IoU ≥{iou.value:.2f}. '
                        'Counts are relative to native GT; annotation completeness is not certified.')
            message.value=f'<b>Source frame {frame}</b> — {detail}'
            return frame
        message.value=f'No later {kind} frames with eligible exact coverage in this video.'
        return None

    buttons=[]
    for kind,label in [('labelled','Next labelled frame'),('FP','Next FP'),('FN','Next FN')]:
        button=W.Button(description=label)
        def clicked(_,event=kind):
            try:jump(event)
            except Exception as exc:message.value='Cannot jump: '+html.escape(str(exc))
        button.on_click(clicked);buttons.append(button)
    controls=W.VBox([W.HBox(buttons),W.HBox([panel,boxes_only]),iou,message])
    # Public handles also support keyboard/script navigation and verification.
    controls.jump=jump;controls.error_panel=panel;controls.boxes_only=boxes_only
    controls.match_iou=iou;controls.message=message
    review.jump_controls=controls
    return controls
