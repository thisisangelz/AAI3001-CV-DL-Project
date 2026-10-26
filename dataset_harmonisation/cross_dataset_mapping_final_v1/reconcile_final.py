"""Freeze project mappings from authoritative review evidence, without labels.

Only stdlib is used. Source workbooks are parsed as data (no macros/formulas
executed). Every output is confined to this new directory and exclusive-create.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import posixpath
from pathlib import Path, PurePosixPath
import re
import sys
import unicodedata
import xml.etree.ElementTree as ET
import zipfile

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
PREVIOUS = PROJECT / 'data_quality/cross_dataset_mapping_reconciliation_v2'
ZIP_PATH = Path(r'C:\Users\user\Downloads\manual_mapping_review_v2\manual_mapping_review_v2.zip')
PROMPT = Path(r'C:\Users\user\.codex\attachments\cbd649f0-b7e8-43a2-a775-48f85a6f0b1e\Pasted text.txt')
NS = {'m':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
RNS = '{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id'
FINAL_COLUMNS = ['source_dataset','source_label','chimpact_target','final_status','mapping_relation','mapping_scope','training_use',
    'reviewer_count','reviewer_agreement_status','reviewer_names','reviewer_decisions','reviewer_reasons','source_definition',
    'chimpact_definition','version_caveat','final_reason','provenance_source_files']
LONG_COLUMNS = ['review_id','source_dataset','source_label','proposed_chimpact_target','reviewer_name','original_decision',
    'normalized_decision','reviewer_reason','reviewer_notes','source_file','source_sheet','source_row']
SOURCE_LABELS = ['walking','running','standing','sitting','climbing_up','climbing_down','hanging']
VERSION_CAVEAT = "The local seven-class release's exact operational definitions were not fully proven identical to the later eight-class ethogram. This is a documentation/version caveat, not a reason to reopen the frozen mapping review."
CAMERA_REASON = 'Group decision to remove camera_interaction from the harmonized task. The source label also includes non-contact camera approach/staring, so no reliable class-wide ChimpACT mapping is used.'


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def destination(relative):
    p=(ROOT / relative).resolve()
    require(p.is_relative_to(ROOT) and p!=ROOT, 'Output escaped final-mapping directory')
    p.parent.mkdir(parents=True,exist_ok=True)
    return p


def save_json(relative,value):
    with destination(relative).open('x',encoding='utf-8') as f:
        json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write('\n')


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def read_json(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def read_csv(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def identity(name):
    return ' '.join(unicodedata.normalize('NFKC',name).split()).casefold()


def normalize(value,target):
    token=' '.join(value.strip().casefold().replace('_',' ').split())
    if token in {'map','accept','accepted'}:return 'MAP'
    if token=='map to '+target.casefold() and target:return 'MAP'
    if token in {'do not map','dont map','do not accept','reject','rejected'}:return 'DO_NOT_MAP'
    if token in {'conditional','conditional instance mapping','map conditionally'}:return 'CONDITIONAL_INSTANCE_MAPPING'
    if token in {'unsure','uncertain','not sure'}:return 'UNSURE'
    # A vague comment, empty cell or unknown wording is NOT a human UNSURE vote.
    return ''


def letters(n):
    result=''
    while n:
        n,r=divmod(n-1,26);result=chr(65+r)+result
    return result


def spreadsheet_tables(data,filename):
    if filename.lower().endswith('.csv'):
        text=data.decode('utf-8-sig')  # strict decoding: never replace human text
        reader=csv.reader(io.StringIO(text,newline=''))
        records=[];start=1
        for number,values in enumerate(reader,1):
            records.append(dict(row=number,values={letters(i+1):v for i,v in enumerate(values)},
                                physical_start_line=start,physical_end_line=reader.line_num))
            start=reader.line_num+1
        return [dict(sheet='CSV',rows=records,merged_ranges=[],formulas={})]
    require(filename.lower().endswith('.xlsx'),'Unrecognised spreadsheet format')
    with zipfile.ZipFile(io.BytesIO(data)) as book:
        ss=[]
        if 'xl/sharedStrings.xml' in book.namelist():
            ss=[''.join(t.text or '' for t in si.iter('{'+NS['m']+'}t')) for si in ET.fromstring(book.read('xl/sharedStrings.xml'))]
        workbook=ET.fromstring(book.read('xl/workbook.xml'))
        rels=ET.fromstring(book.read('xl/_rels/workbook.xml.rels'))
        rels={r.get('Id'):r.get('Target') for r in rels}
        tables=[]
        for sheet in workbook.find('m:sheets',NS):
            target=rels[sheet.get(RNS)]
            member=target.lstrip('/') if target.startswith('/') else posixpath.normpath(posixpath.join('xl',target))
            root=ET.fromstring(book.read(member));records=[];formulas={}
            for row in root.findall('m:sheetData/m:row',NS):
                values={}
                for cell in row.findall('m:c',NS):
                    address=cell.get('r');col=re.match(r'[A-Z]+',address)[0]
                    v=cell.find('m:v',NS);value='' if v is None or v.text is None else v.text
                    kind=cell.get('t')
                    if kind=='s':value=ss[int(value)] if value else ''
                    elif kind=='inlineStr':value=''.join(t.text or '' for t in cell.findall('.//m:t',NS))
                    values[col]=value
                    formula=cell.find('m:f',NS)
                    if formula is not None:formulas[address]=formula.text or ''
                records.append(dict(row=int(row.get('r')),values=values))
            tables.append(dict(sheet=sheet.get('name'),rows=records,merged_ranges=[m.get('ref') for m in root.findall('m:mergeCells/m:mergeCell',NS)],formulas=formulas))
        return tables


def dict_rows(table):
    rows=table['rows']
    if not rows:return []
    header=rows[0]['values']
    require(len(set(header.values()))==len(header),'Duplicate source spreadsheet column names')
    return [dict(source_row=r['row'],fields={name:r['values'].get(col,'') for col,name in header.items()},
                 cells={name:col+str(r['row']) for col,name in header.items()},
                 raw_cells=r['values'],physical_start_line=r.get('physical_start_line'),physical_end_line=r.get('physical_end_line')) for r in rows[1:] if any(r['values'].values())]


def snapshot():
    strict={ZIP_PATH,PROMPT,PROJECT/'dataset_harmonisation/manual_mapping_template.xlsx',PROJECT/'data/ChimpACT_release_v1/action_list.txt'}
    strict.update(p for p in PREVIOUS.rglob('*') if p.is_file())
    strict.update(p for p in (PROJECT/'dataset_harmonisation').rglob('*') if p.is_file())
    metadata={}
    for dataset in ['ChimpACT_release_v1','PanAf500','PanAf500_chimp','chimpbehave']:
        for p in (PROJECT/'data'/dataset).rglob('*'):
            if not p.is_file():continue
            st=p.stat();metadata[str(p.resolve())]=dict(size=st.st_size,mtime_ns=st.st_mtime_ns)
            if p.suffix.lower() not in {'.mp4','.avi','.mov','.mkv','.jpg','.jpeg','.png','.zip','.tar','.gz'}:strict.add(p)
    fingerprints={}
    for i,p in enumerate(sorted(strict),1):
        st=p.stat();fingerprints[str(p.resolve())]=dict(size=st.st_size,mtime_ns=st.st_mtime_ns,sha256=sha(p))
        if i%250==0:print(f'Protect annotations/canonical/review inputs: {i}/{len(strict)}',flush=True)
    save_json('integrity_before.json',dict(sha256_inputs=fingerprints,dataset_metadata=metadata))
    print(f'Protected {len(fingerprints)} content hashes and {len(metadata)} dataset file metadata entries',flush=True)


def prepare():
    require(not destination('review_evidence.json').exists(),'Prepared evidence already exists; do not silently replace frozen sources')
    snapshot()
    previous={p.name:read_csv(p) for p in PREVIOUS.glob('*.csv')}
    require({'OLD_VS_CHIMPACT_MAPPING.csv','UNRESOLVED_MAPPING_DECISIONS.csv','SOURCE_LABEL_DEFINITIONS.csv'}<=set(previous),'Previous tables missing')
    for name in ['MAPPING_RECONCILIATION_REPORT.md','LABEL_AVAILABILITY_POLICY.md']:
        require(bool((PREVIOUS/name).read_text(encoding='utf-8').strip()),'Empty prior policy/report')
    provenance=read_json(PREVIOUS/'mapping_provenance.json')
    native=provenance['canonical_class_names']
    action_list=(PROJECT/'data/ChimpACT_release_v1/action_list.txt').read_text()
    ids={int(i)-1:n for n,i in re.findall(r'name:\s*"([^"]+)"\s*id:\s*(\d+)',action_list)}
    require(len(native)==23 and native==[ids[i] for i in range(23)] and native[0]=='moving','ChimpACT taxonomy/index contract failure')
    file_inventory=[];all_rows=[];evidence=[];hash_groups=defaultdict(list)
    with zipfile.ZipFile(ZIP_PATH) as archive:
        require(archive.testzip() is None,'Corrupt authoritative ZIP')
        members=archive.infolist()
        require(len({m.filename for m in members})==len(members),'Duplicate ZIP member names')
        require(not any(Path(m.filename).suffix.lower() in {'.mp4','.avi','.mov','.mkv'} for m in members),'Unexpected media in spreadsheet-only authority')
        for member in members:
            if member.is_dir() or Path(member.filename).suffix.lower() not in {'.csv','.xlsx'}:continue
            rel=PurePosixPath(member.filename)
            require(not rel.is_absolute() and '..' not in rel.parts and '\\' not in member.filename,'Unsafe ZIP path')
            data=archive.read(member);fingerprint=sha_bytes(data);hash_groups[fingerprint].append(member.filename)
            extracted=destination('sources/'+member.filename)
            with extracted.open('xb') as f:f.write(data)
            tables=spreadsheet_tables(data,member.filename)
            source_info=dict(source_file=member.filename,sha256=fingerprint,size=len(data),extracted_path=str(extracted.relative_to(ROOT)).replace('\\','/'),sheets=[])
            for table in tables:
                records=dict_rows(table)
                is_review=bool(records and 'reviewer_decision' in records[0]['fields'])
                populated=0
                for row in records:
                    fields=row['fields'];entry=dict(source_file=member.filename,source_sheet=table['sheet'],source_row=row['source_row'],
                        cell_provenance=row['cells'],literal_fields=fields,raw_cells=row['raw_cells'],
                        physical_start_line=row['physical_start_line'],physical_end_line=row['physical_end_line'],source_role='REVIEW_TABLE' if is_review else 'TECHNICAL_VERIFICATION_ONLY')
                    all_rows.append(entry)
                    if not is_review or not any(fields.get(k,'') for k in ['reviewer_decision','reviewer_name','reviewer_reason','reviewer_notes']):continue
                    require(all(k in fields for k in ['mapping_id','source_dataset','source_label','proposed_chimpact_target','reviewer_name']),'Unexpected review schema')
                    require(bool(fields['reviewer_name'].strip()),'Unnamed reviewer evidence: '+member.filename)
                    reviewer_formula_cells={row['cells'][k] for k in ['reviewer_decision','reviewer_name','reviewer_reason','reviewer_notes']}
                    require(not reviewer_formula_cells.intersection(table['formulas']),'Reviewer formula requires explicit cached-value interpretation')
                    normalized=normalize(fields['reviewer_decision'],fields['proposed_chimpact_target'])
                    require(normalized or not fields['reviewer_decision'].strip(),'Unknown explicit decision vocabulary; preserve and inspect instead of guessing')
                    result=dict(review_id=fields['mapping_id'],source_dataset=fields['source_dataset'],source_label=fields['source_label'],
                        proposed_chimpact_target=fields['proposed_chimpact_target'],reviewer_name=fields['reviewer_name'],
                        original_decision=fields['reviewer_decision'],normalized_decision=normalized,
                        reviewer_reason=fields.get('reviewer_reason',''),reviewer_notes=fields.get('reviewer_notes',''),
                        source_file=member.filename,source_sheet=table['sheet'],source_row=row['source_row'])
                    evidence.append(dict(record=result,origin='AUTHORITATIVE_ZIP',cell_provenance=row['cells'],merged_reason_context=None))
                    populated+=1
                source_info['sheets'].append(dict(name=table['sheet'],data_rows=len(records),is_review_table=is_review,reviewer_records=populated,merged_ranges=table['merged_ranges'],formulas=table['formulas']))
            file_inventory.append(source_info)
            print('Parsed:',member.filename,'—',sum(s['reviewer_records'] for s in source_info['sheets']),'review decisions',flush=True)
    # Exact duplicate submissions retain all locations but are not independent votes.
    merged={};duplicates=[]
    for item in evidence:
        r=item['record'];key=(identity(r['reviewer_name']),r['review_id'],r['source_dataset'],r['source_label'],r['proposed_chimpact_target'],r['original_decision'],r['reviewer_reason'],r['reviewer_notes'])
        if key in merged:
            merged[key].setdefault('duplicate_locations',[]).append(item)
            duplicates.append(item)
        else:merged[key]=item
    evidence=list(merged.values());zip_keys={(e['record']['source_dataset'],e['record']['source_label']) for e in evidence}
    # Carry forward ONLY non-overlapping legacy relationships. Never count legacy
    # overlapping rows as current agreement or turn canonical anchors into mappings.
    legacy_file=PROJECT/provenance['original_review_workbook']
    actual=spreadsheet_tables(legacy_file.read_bytes(),legacy_file.name)[0]
    actual_rows={r['source_row']:r['fields'] for r in dict_rows(actual)}
    legacy_disposition=[]
    old_map={(r['source_dataset'],r['source_label']):r for r in previous['OLD_VS_CHIMPACT_MAPPING.csv']}
    for old in provenance['original_review_rows']:
        row=actual_rows[old['worksheet_row']]
        for key in ['reviewer_decision','reviewer_name','notes']:
            require(row[key]==old.get(key,''),'Legacy evidence differs from prior reconciliation: '+key)
        require(row['reason']==old['reason'],'Legacy literal reason differs')
        key=(old['dataset'],old['original_action'])
        status='CANONICAL_ANCHOR_CONTEXT_ONLY' if old['dataset']=='ChimpACT' else 'SUPERSEDED_BY_ZIP' if key in zip_keys else 'CARRIED_FORWARD_NONOVERLAPPING'
        legacy_disposition.append(dict(original=old,status=status))
        if status!='CARRIED_FORWARD_NONOVERLAPPING':continue
        target=old_map[key]['proposed_chimpact_target']
        target='' if target not in native else target
        # ACCEPT of the old hanging common category is not approval of any native
        # ChimpACT target. Preserve it, but do NOT invent MAP/DO_NOT_MAP/UNSURE.
        normalized=normalize(old['reviewer_decision'],target) if target else ''
        result=dict(review_id=f'LEGACY-manual_mapping_template-r{old["worksheet_row"]:04d}',
            source_dataset=key[0],source_label=key[1],proposed_chimpact_target=target,
            reviewer_name=old['reviewer_name'],original_decision=old['reviewer_decision'],normalized_decision=normalized,
            reviewer_reason=old['reason'],reviewer_notes=old.get('notes',''),source_file=provenance['original_review_workbook'],
            source_sheet=provenance['original_review_worksheet'],source_row=old['worksheet_row'])
        evidence.append(dict(record=result,origin='NONOVERLAPPING_LEGACY',cell_provenance=old['literal_cells'],
            merged_reason_context=dict(range=old['merged_reason_range'],anchor=old['merged_reason_anchor'],text=old['merged_reason_context']),
            normalization_note='No native target proposal: legacy source-category ACCEPT is not a native mapping vote.' if not target else 'ACCEPT preserved as MAP for the previously reconciled coarse native target; original common category is retained in legacy_disposition.'))
    duplicate_files=[dict(sha256=h,source_files=names) for h,names in hash_groups.items() if len(names)>1]
    audit=dict(authoritative_zip=dict(path=str(ZIP_PATH),sha256=sha(ZIP_PATH),size=ZIP_PATH.stat().st_size),
        spreadsheet_files=file_inventory,all_spreadsheet_rows=all_rows,reviewer_evidence=evidence,
        duplicate_spreadsheet_hash_groups=duplicate_files,duplicate_review_record_locations=duplicates,
        legacy_disposition=legacy_disposition,native_classes=native,index_contract=provenance['index_contract'])
    save_json('review_evidence.json',audit)
    final=build_final(audit,previous)
    save_json('tables.json',[
        dict(path=str(destination('FINAL_MAPPING_DECISIONS.csv')),columns=FINAL_COLUMNS,rows=final),
        dict(path=str(destination('REVIEWER_DECISIONS_LONG.csv')),columns=LONG_COLUMNS,rows=[e['record'] for e in evidence])])
    write_report(audit,final)
    print('Prepared',len(evidence),'unique evidence records including',sum(e['origin']=='AUTHORITATIVE_ZIP' for e in evidence),'authoritative ZIP records; final relationships',len(final),flush=True)


def build_final(audit,previous):
    old={(r['source_dataset'],r['source_label']):r for r in previous['OLD_VS_CHIMPACT_MAPPING.csv']}
    definitions={(r['source_dataset'],r['source_label']):r for r in previous['SOURCE_LABEL_DEFINITIONS.csv']}
    native=audit['native_classes'];final=[]
    for dataset in ['PanAf500','ChimpBehave']:
        labels=SOURCE_LABELS+(['sitting_on_back','camera_interaction'] if dataset=='PanAf500' else [])
        for label in labels:
            key=dataset,label;prior=old[key];source=definitions[key]
            target={'walking':'moving','running':'moving','standing':'resting','sitting':'resting','climbing_up':'climbing','climbing_down':'climbing','sitting_on_back':'being carried'}.get(label,'')
            status='CONDITIONAL_INSTANCE_MAPPING' if label=='sitting_on_back' else 'EXCLUDE_SOURCE_LABEL' if label=='camera_interaction' else 'UNMAPPED' if label=='hanging' else 'MAP'
            relation={'MAP':'SOURCE_NARROWER_THAN_TARGET','CONDITIONAL_INSTANCE_MAPPING':'CONDITIONAL','EXCLUDE_SOURCE_LABEL':'EXCLUDED_BY_PROJECT_POLICY','UNMAPPED':'NO_DIRECT_MATCH'}[status]
            scope={'MAP':'CLASS_WIDE','CONDITIONAL_INSTANCE_MAPPING':'INSTANCE_LEVEL','EXCLUDE_SOURCE_LABEL':'NONE','UNMAPPED':'NONE'}[status]
            use={'MAP':'INCLUDE','CONDITIONAL_INSTANCE_MAPPING':'CONDITIONAL','EXCLUDE_SOURCE_LABEL':'EXCLUDE','UNMAPPED':'NO_SUPERVISION'}[status]
            records=[e['record'] for e in audit['reviewer_evidence'] if (e['record']['source_dataset'],e['record']['source_label'])==key]
            names={identity(r['reviewer_name']):r['reviewer_name'] for r in records}
            decisions={r['normalized_decision'] for r in records if r['normalized_decision']}
            if 'MAP' in decisions and 'DO_NOT_MAP' in decisions:agreement='DISAGREEMENT_INSTANCE_DEPENDENT'
            elif decisions=={'UNSURE'}:agreement='AGREEMENT_UNSURE' if len(names)>1 else 'SINGLE_REVIEWER_UNSURE'
            elif not decisions:agreement='LEGACY_SOURCE_CATEGORY_ONLY_NO_NATIVE_VOTE'
            else:agreement='SINGLE_REVIEWER_CONSISTENT' if len(names)==1 else 'AGREEMENT'
            if status=='MAP':
                require(not (decisions-{'MAP'}),'Contradictory explicit ZIP evidence needs documented policy correction: '+str(key))
                reason='Frozen project-approved positive coarsening to the existing native ChimpACT class; reviewed examples support this relationship. Not exact equivalence, exhaustive label coverage or a majority-vote ontology inference.'
                if label=='sitting' and dataset=='PanAf500':reason+=' The group explicitly adopts class-wide sitting -> resting despite the older contact/stationarity boundary concern. Three final ZIP examples are MAP for stationary sitting; these examples do not prove a universal source definition.'
            elif status=='CONDITIONAL_INSTANCE_MAPPING':
                reason='Retain only INSTANCE_LEVEL eligibility: the passenger must be actually transported on another chimp\'s body for more than 2 steps. Damien MAP and Wei Yang DO_NOT_MAP disagree on MCC-02-1, while Wei Yang MAP on MCC-02-2/3 describes moving carriers. This demonstrates why no class-wide rule or majority vote is used. These review entries are not automatically applied as per-instance target approvals.'
            elif status=='EXCLUDE_SOURCE_LABEL':reason=CAMERA_REASON
            else:reason='No reliable direct native ChimpACT equivalent is adopted. Keep the valid source hanging behaviour and provenance, but provide no native supervision. Legacy ACCEPT referred to the old hanging source/common category, not approval of resting, climbing or any other native target.'
            caveat=VERSION_CAVEAT if dataset=='ChimpBehave' else source['version_applicability']
            srcdef=source['source_definition']
            if dataset=='ChimpBehave':srcdef+=' Published later eight-class comparator ONLY: '+source['published_later_definition']
            chdef=prior['chimpact_definition'] if target else 'No native target assigned.'
            files=sorted({r['source_file'] for r in records}|{str((PREVIOUS/'OLD_VS_CHIMPACT_MAPPING.csv').relative_to(PROJECT)),str((PREVIOUS/'SOURCE_LABEL_DEFINITIONS.csv').relative_to(PROJECT))})
            final.append(dict(source_dataset=dataset,source_label=label,chimpact_target=target,final_status=status,mapping_relation=relation,
                mapping_scope=scope,training_use=use,reviewer_count=len(names),reviewer_agreement_status=agreement,
                reviewer_names=json.dumps(list(names.values()),ensure_ascii=False),
                reviewer_decisions=json.dumps([{k:r[k] for k in ['review_id','reviewer_name','original_decision','normalized_decision','source_file','source_sheet','source_row']} for r in records],ensure_ascii=False),
                reviewer_reasons=json.dumps([{k:r[k] for k in ['review_id','reviewer_name','reviewer_reason','reviewer_notes']} for r in records],ensure_ascii=False),
                source_definition=srcdef,chimpact_definition=chdef,version_caveat=caveat,final_reason=reason,
                provenance_source_files=json.dumps(files,ensure_ascii=False)))
    require(len(final)==16,'Unexpected final relationship count')
    return final


def write_report(audit,final):
    counts=Counter(r['final_status'] for r in final)
    evidence=audit['reviewer_evidence'];zip_e=[e for e in evidence if e['origin']=='AUTHORITATIVE_ZIP'];legacy=[e for e in evidence if e['origin']=='NONOVERLAPPING_LEGACY']
    review_files=sum(any(s['is_review_table'] for s in f['sheets']) for f in audit['spreadsheet_files'])
    rows=['| Dataset | Source label | ChimpACT target | Final status | Scope | Training use | Reviewers |',
          '|---|---|---|---|---|---|---:|']
    rows += ['| '+' | '.join(str(r[k]) or '—' for k in ['source_dataset','source_label','chimpact_target','final_status','mapping_scope','training_use','reviewer_count'])+' |' for r in final]
    text=f'''# Final cross-dataset mapping reconciliation

Status: **FROZEN — FINAL_MAPPING_V1**. The mapping review is now closed. No further manual review is requested, and no label generation or conditional mapping is applied in this task.

## Final decisions

**16 relationships: {counts['MAP']} MAP, {counts['UNMAPPED']} UNMAPPED, {counts['CONDITIONAL_INSTANCE_MAPPING']} CONDITIONAL_INSTANCE_MAPPING, {counts['EXCLUDE_SOURCE_LABEL']} EXCLUDE_SOURCE_LABEL.** Only the existing 23 native ChimpACT classes are eligible targets. No new mapping or action class was introduced.

{chr(10).join(rows)}

All MAP relations use SOURCE_NARROWER_THAN_TARGET, not EXACT_EQUIVALENT. The condition uses CONDITIONAL; hanging uses NO_DIRECT_MATCH; camera interaction uses EXCLUDED_BY_PROJECT_POLICY. ChimpBehave's unverified release equivalence is retained separately in version_caveat rather than treating project approval as exact ontology equivalence or reopening review.

## Authoritative evidence and counts

Authoritative archive: `{ZIP_PATH}`; SHA-256 `{audit['authoritative_zip']['sha256']}`. The archive contains no videos; no media was recovered, created or requested. The archive's guide/README text is contextual documentation, not an instruction to reopen review.

- **{len(audit['spreadsheet_files'])} spreadsheet files parsed**, consisting of **{review_files} review tables** (nine updated CSVs, two XLSX workbooks and the blank master) plus two technical verification CSVs. Technical verification rows are inventoried but are not human decisions.
- The ZIP provides **{len(zip_e)} unique reviewer records** across 27 reviewed mapping/example IDs: 27 by Wei Yang and six by Damien. The 27 blank master rows are not new reviewers, disagreements, implicit acceptances or UNSURE votes.
- **{len(legacy)} non-overlapping legacy records** are carried forward from the existing reconciliation's original workbook evidence. Thus REVIEWER_DECISIONS_LONG.csv contains **{len(evidence)} active evidence records** in total. They represent **two people**, not 40 independent reviewers. The final response's unique-reviewer-record count includes this explicitly identified carry-forward evidence; the parsed-review-file count refers to the authoritative ZIP's review tables.
- Seven overlapping foreign legacy rows are superseded by final ZIP evidence. Three legacy ChimpACT rows remain canonical anchor context only, not additional foreign mappings. All 17 original legacy rows, their literal cells, merged-reason contexts and disposition are preserved in review_evidence.json.
- Hash duplicate groups: {len(audit['duplicate_spreadsheet_hash_groups'])}. Identical repeated submission locations deduplicated: {len(audit['duplicate_review_record_locations'])}. Deduplication uses reviewer identity plus review/example, source/target and the literal decision/reason/notes. Differing opinions or revised wording are not discarded. Same person's repeated examples/submissions never increase reviewer_count. The two authoritative XLSX workbooks are Damien's evidence, NOT duplicates of Wei Yang's updated CSVs; both are retained.

## Literal values and normalization

Original decision, name, reason, notes, IDs, sheet and row remain unchanged. Full source rows/cells, CSV physical-line spans, sheet names, spreadsheet SHA-256 and byte-identical extracted copies are preserved. UTF-8 CSV text is decoded strictly, including smart apostrophes and original spelling errors. No vague note is converted into a vote. The spreadsheet skill's table round-trip checks verify the delivered CSV values without rewriting source workbooks.

Clear MAP/ACCEPT wording normalizes to MAP; `map to being carried` normalizes to MAP for that proposed target. DO_NOT_MAP, CONDITIONAL_INSTANCE_MAPPING and UNSURE retain their respective meanings. Whitespace/case normalization is for classification/identity only, not literal reviewer fields. Two legacy hanging ACCEPT rows leave normalized_decision **blank**: they accepted the old hanging common category but did not propose a native ChimpACT target. Blank here means no interpretable native-mapping decision, not a new decision vocabulary value and not an invented UNSURE vote. Their literal ACCEPT remains preserved. No reviewer wording declares a new explicit project-wide final policy that contradicts the requested final table.

Merged legacy reason cells are not filled down into literal row reasons: each blank merged child stays blank. The merged-range/anchor/group context is separately preserved in review_evidence.json. Native targets for the five carried-forward positive legacy rows come from the earlier reconciliation of horizontal_locomotion, vertical_locomotion and stationary_posture, not a claim that those native names were literally typed by the original reviewer. All originals remain inspectable.

## Disagreement resolution — no majority vote

**One mapping relationship has substantive disagreement: PanAf500 sitting_on_back. One shared example, MCC-02-1, has opposing MAP/DO_NOT_MAP decisions.** Damien marks all three examples `map to being carried`, reason `exactly the same behaviour, just different label`. Wei Yang marks MCC-02-1 DO_NOT_MAP because the adult does not transport the passenger for more than two steps, and MCC-02-2/3 MAP because the adult moves with the passenger. Both reviewers' full reasons/notes are preserved, not averaged or replaced.

The final decision is **CONDITIONAL_INSTANCE_MAPPING, INSTANCE_LEVEL, CONDITIONAL**, not class-wide MAP. ChimpACT being carried requires actual transport on another chimp's body for **more than 2 steps**, with the passenger as the target. A stationary passenger does not establish that criterion. Selected MAP examples do not establish that every source instance qualifies; the source back-sitting definition does not require movement. No source instance was approved/relabelled automatically here. No majority tally determines the ontology.

Camera interaction has six UNSURE records from two reviewers, not opposing positive/negative votes and not six independent people. The explicit project decision settles it as exclusion, not more review. Other finalized ZIP mappings are consistent MAP examples from one reviewer; single-reviewer consistency is not multi-reviewer consensus. Older overlapping ACCEPT rows are not reintroduced to manufacture agreement.

## Camera interaction — exclusion is distinct from unknown supervision

Final status **EXCLUDE_SOURCE_LABEL**, mapping scope **NONE**, training use **EXCLUDE**, native target **empty**. Reason:

> {CAMERA_REASON}

This policy drops camera_interaction samples from future harmonized training, even though their original source annotation is retained for provenance/exclusion logs. They must NOT map globally or conditionally to manipulating object, touching or any other native class. Do NOT retain camera-interaction-only examples as all-UNKNOWN training rows. The positive historical proposed-target string remains only in reviewer evidence, never as the final target. This table records the future exclusion rule; no source sample is deleted or harmonized label generated now.

Hanging is different: UNMAPPED / NO_SUPERVISION retains a valid source behaviour and provenance but supplies no native target. It is not an implicit resting/climbing/background mapping and is not the camera-interaction exclusion policy.

## Definitions, version limits and indexing

Native definitions are the recorded official ChimpACT Appendix A.1 ethogram, already preserved in the previous reconciliation: [Table A1](https://arxiv.org/html/2310.16447v1#A1.T1). Moving is horizontal travel, climbing vertical travel, resting stationary posture including sitting/standing, and being carried is >2-step body transport. Source definitions and their references remain in SOURCE_LABEL_DEFINITIONS.csv of the prior package; final CSV rows retain those definitions. No new mapping research was performed.

{VERSION_CAVEAT} The later eight-class author ethogram is explicitly labelled a comparator, not silently substituted as the local seven-class release's proven definition. Six ChimpBehave MAPs are frozen project-approved coarsenings despite that recorded uncertainty. No swinging class is introduced. For PanAf sitting, the old source contact/stationarity concern is retained as provenance; the group's current explicit class-wide MAP and three stationary reviewed examples settle this project's policy without claiming that three clips prove a source-wide logical identity.

Index contract checked against all 23 entries in action_list.txt: raw ChimpACT ID r = model class index r, 0..22; action_list ID = r+1, 1..23. Raw/model **0 is moving**. No +1/-1 conversion is applied to model indices. Historical common labels remain provenance, not new native classes.

## Label availability policy for the NEXT stage

**A positive source mapping only establishes the mapped ChimpACT class as POSITIVE. It does NOT make all other ChimpACT classes NEGATIVE.** Example: approved PanAf walking -> moving means moving = POSITIVE. All unavailable ChimpACT classes remain **UNKNOWN**, unless the source explicitly annotates them under a trusted policy. Source single-label exclusivity is not evidence that all 22 other native classes are absent.

UNMAPPED hanging supplies no fabricated positive; unavailable targets remain UNKNOWN. CONDITIONAL_INSTANCE_MAPPING supplies no positive until the exact instance/time/individual satisfies the condition. EXCLUDE_SOURCE_LABEL camera_interaction produces no harmonized training row at all. A later implementation must respect these differences and retain source/individual/time provenance. No targets, label-availability masks or training files are created here.

## Preservation, reproducibility and frozen status

Only this new final-mapping directory is writable by the reconciliation code. Original ZIP, source spreadsheets, source annotation/canonical tables and all previous reconciliation outputs are preserved. Original dataset files are inventoried before/after by size/mtime; annotations/canonical/reviewer/reconciliation files additionally have SHA-256 checks. Large media/archive files are not rehashed merely for reconciliation and are never opened for writing. The exact coverage and final check results are recorded in MAPPING_PROVENANCE_FINAL.json.

No Cleanlab artifact, score or flag is used as mapping evidence. No models, feature extraction, retraining, Cleanlab run, new review media, conditional labels, harmonized targets or masks are generated. No original split or dataset file is changed. Prior reconciliation suggestions are not overwritten; the new final table explicitly supersedes their decisions for downstream target generation. File hashes freeze these outputs logically without changing filesystem permissions or preventing the user's future versioning.

**Mapping review is frozen at FINAL_MAPPING_V1.** The next authorized stage may consume this table, but is not begun here. MAPPING_PROVENANCE_FINAL.json records archive/member fingerprints, all reviewer provenance, duplicate handling, supersession, normalization, exact project policy, validation and output hashes (the JSON itself is excluded from its own hash to avoid circularity).
'''
    with destination('FINAL_MAPPING_REPORT.md').open('x',encoding='utf-8') as f:f.write(text)


def verify():
    audit=read_json(destination('review_evidence.json'));tables=read_json(destination('tables.json'))
    checks={}
    def check(name,value):
        require(value,name);checks[name]='PASS';print('PASS:',name,flush=True)
    for t in tables:
        actual=read_csv(t['path'])
        expected=[{k:str(r.get(k,'')) for k in t['columns']} for r in t['rows']]
        check('Exact CSV round trip '+Path(t['path']).name,actual==expected)
    final=tables[0]['rows'];long=tables[1]['rows']
    check('16 unique final source relationships',len(final)==len({(r['source_dataset'],r['source_label']) for r in final})==16)
    check('Expected frozen status counts',dict(Counter(r['final_status'] for r in final))=={'MAP':12,'UNMAPPED':2,'CONDITIONAL_INSTANCE_MAPPING':1,'EXCLUDE_SOURCE_LABEL':1})
    camera=next(r for r in final if r['source_label']=='camera_interaction')
    check('Camera exclusion is exact and cannot be a positive final mapping',camera['chimpact_target']=='' and camera['mapping_scope']=='NONE' and camera['final_status']=='EXCLUDE_SOURCE_LABEL' and camera['training_use']=='EXCLUDE' and camera['mapping_relation']=='EXCLUDED_BY_PROJECT_POLICY' and camera['final_reason']==CAMERA_REASON)
    back=next(r for r in final if r['source_label']=='sitting_on_back')
    check('Back-sitting is strictly instance-conditional, never global',back['mapping_scope']=='INSTANCE_LEVEL' and back['training_use']=='CONDITIONAL' and back['final_status']=='CONDITIONAL_INSTANCE_MAPPING' and back['chimpact_target']=='being carried')
    check('Version caveat retained on every ChimpBehave row',all(VERSION_CAVEAT==r['version_caveat'] for r in final if r['source_dataset']=='ChimpBehave'))
    check('No exact-equivalence claim',all(r['mapping_relation']!='EXACT_EQUIVALENT' for r in final))
    check('Two people counted, not their examples',{identity(r['reviewer_name']) for r in long}=={'damien','wei yang'} and all(r['reviewer_count']<=2 for r in final))
    check('Authoritative complete reviewer extraction and non-overlap carry-forward',len(long)==40 and sum(e['origin']=='AUTHORITATIVE_ZIP' for e in audit['reviewer_evidence'])==33 and sum(e['origin']=='NONOVERLAPPING_LEGACY' for e in audit['reviewer_evidence'])==7)
    check('Legacy overlapping/anchor evidence not double counted',Counter(r['status'] for r in audit['legacy_disposition'])==Counter({'SUPERSEDED_BY_ZIP':7,'CARRIED_FORWARD_NONOVERLAPPING':7,'CANONICAL_ANCHOR_CONTEXT_ONLY':3}))
    check('Only one disagreement relationship',sum(r['reviewer_agreement_status']=='DISAGREEMENT_INSTANCE_DEPENDENT' for r in final)==1)
    check('No fabricated normalized native vote for legacy hanging',all(r['normalized_decision']=='' and r['proposed_chimpact_target']=='' and r['original_decision']=='ACCEPT' for r in long if r['source_label']=='hanging'))
    with zipfile.ZipFile(ZIP_PATH) as archive:
        check('All 14 ZIP spreadsheet members inventoried',len(audit['spreadsheet_files'])==sum(not m.is_dir() and Path(m.filename).suffix.lower() in {'.csv','.xlsx'} for m in archive.infolist())==14)
        for source in audit['spreadsheet_files']:
            extracted=destination(source['extracted_path'])
            require(sha(extracted)==source['sha256']==sha_bytes(archive.read(source['source_file'])),'Extracted spreadsheet bytes changed')
    check('Byte-identical extracted source spreadsheets',True)
    # Independent reviewer-record equality to every parsed original source row.
    by_location={(e['source_file'],e['source_sheet'],e['source_row']):e['literal_fields'] for e in audit['all_spreadsheet_rows']}
    for e in audit['reviewer_evidence']:
        r=e['record']
        if e['origin']=='AUTHORITATIVE_ZIP':
            original=by_location[r['source_file'],r['source_sheet'],r['source_row']]
            for old,new in [('mapping_id','review_id'),('reviewer_decision','original_decision'),('reviewer_name','reviewer_name'),('reviewer_reason','reviewer_reason'),('reviewer_notes','reviewer_notes'),('source_dataset','source_dataset'),('source_label','source_label'),('proposed_chimpact_target','proposed_chimpact_target')]:
                require(original[old]==r[new],'Human literal value changed')
    check('Every final ZIP literal decision/reason/notes preserved',True)
    before=read_json(destination('integrity_before.json'));changed=[]
    for path,old in before['sha256_inputs'].items():
        p=Path(path);st=p.stat();new=dict(size=st.st_size,mtime_ns=st.st_mtime_ns,sha256=sha(p))
        if new!=old:changed.append(path)
    for path,old in before['dataset_metadata'].items():
        p=Path(path);st=p.stat()
        if dict(size=st.st_size,mtime_ns=st.st_mtime_ns)!=old:changed.append(path)
    check('Source datasets, canonical tables, reviews and old reconciliation unchanged',not changed)
    artifact_checks=read_json(destination('artifact_validation.json'))
    check('Artifact Tool authored both CSVs with exact cell round trips',len(artifact_checks['authored_tables'])==2 and all(t['exact_values'] for t in artifact_checks['authored_tables']))
    check('Independent Artifact Tool XLSX evidence validation',len(artifact_checks['source_workbooks'])==2 and all(t['exact_review_cells'] for t in artifact_checks['source_workbooks']))
    report=(ROOT/'FINAL_MAPPING_REPORT.md').read_text(encoding='utf-8')
    check('Availability and frozen policy documented','UNKNOWN' in report and 'POSITIVE' in report and 'NEGATIVE' in report and 'Mapping review is frozen' in report and 'more than 2 steps' in report)
    provenance=dict(created_utc=datetime.now(timezone.utc).isoformat(),status='FROZEN_FINAL_MAPPING_V1',authoritative_zip=audit['authoritative_zip'],
        extracted_spreadsheets=audit['spreadsheet_files'],review_source_files=[r['source_file'] for r in audit['spreadsheet_files']],
        review_spreadsheet_files_parsed=12,total_zip_spreadsheet_files_parsed=14,zip_unique_reviewer_records=33,
        carried_forward_legacy_records=7,unique_active_reviewer_records=40,unique_reviewers=2,
        final_mapping_relationships=16,final_status_counts=dict(Counter(r['final_status'] for r in final)),reviewer_disagreement_relationships=1,reviewer_disagreement_examples=1,
        reviewer_evidence=audit['reviewer_evidence'],legacy_disposition=audit['legacy_disposition'],
        duplicate_spreadsheet_hash_groups=audit['duplicate_spreadsheet_hash_groups'],duplicate_record_locations=audit['duplicate_review_record_locations'],
        normalization_logic={'MAP':['MAP','accept','map to <exact proposed target>'],'DO_NOT_MAP':['DO_NOT_MAP','reject'],
            'CONDITIONAL_INSTANCE_MAPPING':['CONDITIONAL_INSTANCE_MAPPING','conditional'],'UNSURE':['UNSURE','not sure'],
            'uninterpretable':'blank normalized_decision; preserve literal; never infer vote from notes',
            'legacy_hanging':'Two literal ACCEPTs concern source/common hanging only. No native target was proposed; normalized_decision remains empty, not an invented vote.',
            'identity':'NFKC, collapsed whitespace, casefold for dedup/counts only; original literal names unchanged',
            'record_key':'normalized person + review ID + dataset/label/target + literal decision/reason/notes; differing versions retained'},
        final_policy_logic={'authority':'Latest ZIP supersedes overlapping old foreign reviews; seven non-overlapping rows carried; three ChimpACT anchors context only',
            'no_majority_vote':True,'sitting_on_back':'CONDITIONAL_INSTANCE_MAPPING, INSTANCE_LEVEL, transport passenger >2 steps; no instance labels applied',
            'camera_interaction':{'status':'EXCLUDE_SOURCE_LABEL','scope':'NONE','training_use':'EXCLUDE','target':None,'reason':CAMERA_REASON,'all_unknown_training_row_allowed':False},
            'positive_mapping':'Mapped class POSITIVE only; unavailable native classes UNKNOWN, never automatically NEGATIVE',
            'unmapped':'NO_SUPERVISION; preserve source; no inferred native target','chimpbehave_version_caveat':VERSION_CAVEAT},
        previous_reconciliation_references={str(p.relative_to(PROJECT)):sha(p) for p in PREVIOUS.iterdir() if p.is_file()},
        project_instruction_source={'path':str(PROMPT),'sha256':sha(PROMPT)},native_class_order=audit['native_classes'],index_contract=audit['index_contract'],
        checks=checks,content_hashes_checked=len(before['sha256_inputs']),dataset_metadata_entries_checked=len(before['dataset_metadata']),
        integrity_scope='SHA-256/size/mtime for annotations/canonical/review/reconciliation inputs; size/mtime inventory for all source dataset files. Large media/archive bytes not rehashed; no source-writing code paths.',
        models_run=False,cleanlab_used_as_evidence=False,cleanlab_run=False,review_media_generated=False,harmonized_targets_generated=False,training_masks_created=False,conditional_mappings_applied=False,source_files_modified=False,
        output_hashes={str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in ROOT.rglob('*') if p.is_file() and p.name!='MAPPING_PROVENANCE_FINAL.json'},
        self_hash_note='MAPPING_PROVENANCE_FINAL.json excluded from its own hash map to avoid circularity')
    save_json('MAPPING_PROVENANCE_FINAL.json',provenance)
    print('FINAL PASS:',len(checks),'checks; mapping review frozen',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','verify']);args=parser.parse_args()
    prepare() if args.stage=='prepare' else verify()
