"""把电商评测结果接入已有 import_sweep；不调用模型、不改原始轨迹。"""
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import argparse,base64,hashlib,json,mimetypes,re,sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from life_arena.runtime import trial_outcome


def inside(root, relative):
    path=(root/relative).resolve()
    if not path.is_relative_to(root.resolve()): raise ValueError("包内路径越界")
    return path


def native_judge(trial, domain):
    """原生电商交 answer.md；review.json 是转换后的评审材料，不是模型交付。"""
    if domain != 'shopping':raise ValueError('不是原生电商 trial：'+domain)
    # 与原数据门槛一样，非正常退出不能只凭残留答案判作交付。
    info=json.loads((trial/'result.json').read_text()).get('exception_info')
    if info:return SimpleNamespace(keep=False,reason='did not stop cleanly: '+str(info.get('exception_type') or 'unknown exception'))
    answer=trial/'artifacts/output/answer.md'
    present=answer.is_file() and answer.stat().st_size>0
    return SimpleNamespace(keep=present,reason='' if present else 'missing or empty native deliverable: answer.md')

def decode_parts(content):
    if isinstance(content,list):return content
    if isinstance(content,str):
        remain=content.strip();parts=[];decoder=json.JSONDecoder()
        try:
            while remain:
                value,n=decoder.raw_decode(remain)
                if not isinstance(value,dict) or value.get('type') not in ('image','text'):raise ValueError()
                parts.append(value);remain=remain[n:].lstrip()
            if parts:return parts
        except (ValueError,json.JSONDecodeError):pass
    return [{'type':'text','text':str(content)}]

def evidence(trial):
    traj=json.loads((trial/'agent/trajectory.json').read_text())
    receipts=[json.loads(p.read_text()) for p in sorted((trial/'agent/shopping-tools/tool-events').glob('*.json'))]
    images={im['sha256']:im for event in receipts for im in event.get('images',[])}
    steps=[]
    for i,step in enumerate(traj['steps']):
        observations={x.get('source_call_id'):x for x in (step.get('observation') or {}).get('results',[])}
        calls=[]
        for call in step.get('tool_calls') or []:
            name=call['function_name']
            if name not in ('mcp__shopping__search_ecom','mcp__shopping__fetch_product','mcp__shopping__search_smzdm'):continue
            ob=observations.get(call['tool_call_id'],{})
            block=ob.get('extra',{}).get('tool_result_metadata',{}).get('raw_tool_result',{})
            parts=[]
            for part in decode_parts(block.get('content',ob.get('content',''))):
                if part.get('type')=='text':parts.append({'type':'text','text':part.get('text','')})
                elif part.get('type')=='image' and part.get('source',{}).get('type')=='base64':
                    source=part['source'];raw=base64.b64decode(source['data'],validate=True);mime=source.get('media_type')
                    original=images.get(hashlib.sha256(raw).hexdigest())
                    if original:
                        remote=original['original_path']
                        # Same two layouts as the established shopping build_viewer.
                        if remote.startswith('/logs/agent/'):
                            path=inside(trial/'agent',remote.removeprefix('/logs/agent/'))
                        elif '/shopping/logs/' in remote:
                            path=inside(trial/'agent/shopping-tools',remote.split('/shopping/logs/',1)[1])
                        else:raise ValueError('原图路径不在购物工具留档中')
                        if not path.is_file():raise FileNotFoundError(path)
                        raw=path.read_bytes();mime=mimetypes.guess_type(path.name)[0]
                    if mime not in ('image/jpeg','image/png','image/webp'):raise ValueError('图片格式未支持')
                    parts.append({'type':'image','src':'data:'+mime+';base64,'+base64.b64encode(raw).decode(),'sha256':hashlib.sha256(raw).hexdigest()})
            calls.append({'name':name,'parts':parts})
        if calls:steps.append({'index':i,'ecom':{'calls':calls}})
    return {'steps':steps}

def prepare(source,workspaces,output,batch,prefix,contestant_map=None):
    if not re.fullmatch(r'[A-Za-z0-9_-]+',batch+prefix):raise ValueError('batch/prefix仅允许字母、数字、下划线、短横线')
    source=source.resolve(strict=True);output=output.absolute()
    records=list(map(json.loads,(source/'agent/tasks.jsonl').read_text().splitlines()))
    tasks={x['id']:x for x in records}
    review=json.loads((source/'review/dataset.json').read_text());cases={x['id']:x for x in review['tasks']}
    if len(tasks)!=len(records) or len(cases)!=len(review['tasks']) or tasks.keys()!=cases.keys():raise ValueError('固定题包题号重复或 agent/review 题单不一致')
    for task,record in tasks.items():
        if not re.fullmatch(r'agent-\d+',task):raise ValueError('非法题号：'+task)
        if (hashlib.sha256(record['prompt'].encode()).hexdigest()!=record['prompt_sha256']
                or cases[task]['prompt']!=record['prompt'] or cases[task]['prompt_sha256']!=record['prompt_sha256']):
            raise ValueError('固定题包题面校验失败：'+task)
    output.mkdir(parents=True,exist_ok=False);manifest={'batch':batch,'notes':'本次真实运行；保持执行终态，未自动评分','tasks':[],'excluded_runs':[]};grouped={};seen=set()
    statuses=Counter();artifacts=Counter({'present':0,'missing_or_empty':0});used_identities=set()
    if contestant_map is not None:
        if not isinstance(contestant_map,dict):raise ValueError('正式选手映射必须一一对应')
        for original,canonical in contestant_map.items():
            if not all(isinstance(value,str) and value.count('|')==1 and all(value.split('|')) for value in (original,canonical)):raise ValueError('选手映射须使用完整 model|harness')
            if original.split('|')[1]!=canonical.split('|')[1]:raise ValueError('不能通过映射变更 harness')
        if len(set(contestant_map.values()))!=len(contestant_map):raise ValueError('正式选手映射必须一一对应')
        manifest['contestant_map']=dict(contestant_map)
    for workspace in workspaces:
        for line in (workspace/'jobs/dataset/results.jsonl').read_text().splitlines():
            row=json.loads(line);ident=row['identity'];task=ident['task_id']
            if task not in tasks:raise ValueError('运行题号不在固定题包：'+task)
            if row.get('repeat_index',0)!=0:raise ValueError('请先明确多次重复的导入方案，不自动选最好的一次')
            original=ident['model']['name']+'|'+ident['harness'];used_identities.add(original)
            if contestant_map is not None:
                if original not in contestant_map:raise ValueError('原始选手不在正式身份映射中：'+original)
                model,harness=contestant_map[original].split('|')
            else:model,harness=ident['model']['name'],ident['harness']
            contestant=model+'__'+harness
            if not re.fullmatch(r'[A-Za-z0-9_.:/-]+',contestant):raise ValueError('模型名包含路径控制字符')
            if (task,contestant) in seen:raise ValueError('同题同选手重复，不能自动覆盖')
            seen.add((task,contestant));trial=Path(row['trial_dir']).resolve(strict=True)
            # 标准run manifest必须对应同题；不从任意目录取答案。
            execution=json.loads((trial/'execution-manifest.json').read_text())
            if execution['task_id']!=task:raise ValueError('trial题号不匹配')
            if execution['trial_id']!=row['trial_id']:raise ValueError('trial ID不匹配')
            if execution['identity']!=ident:raise ValueError('trial运行身份不匹配')
            if execution['domain']!='shopping':raise ValueError('不是原生电商 trial')
            answer=trial/'artifacts/output/answer.md';present=answer.is_file() and answer.stat().st_size>0
            # 结束、预算、API 失败仍只走共用分类器；未结束的 trial 不参与分类。
            outcome=trial_outcome.classify(trial,native_judge) if trial_outcome.ended(trial) else None
            status=outcome.status if outcome else 'unfinished'
            reason=outcome.reason if outcome else 'trial_not_ended'
            info={'status':status,'reason':reason,'detail':outcome.detail if outcome else '',
                  'no_artifact':not present,'source_run':str(trial),'source_trial_id':row['trial_id'],
                  'outcome':row['state'],'exception_info':row['exception_info'],'source_identity':ident}
            statuses[status]+=1;artifacts['present' if present else 'missing_or_empty']+=1
            if status not in trial_outcome.COUNTED:
                manifest['excluded_runs'].append({'task_id':task,'contestant':contestant,**info})
                continue
            # 未结束或被排除的 trial 可能还没有 config；只有实际导入才核对冻结题面。
            config=json.loads((trial/'config.json').read_text())
            frozen=Path(config['task']['path'])/'arena_task.json'
            brief=json.loads(frozen.read_text())['brief']
            if hashlib.sha256(brief.encode()).hexdigest()!=tasks[task]['prompt_sha256']:raise ValueError('运行题面与固定题包不一致')
            # 复用规划器已接受的 import_source 证据格式，不能把缺文件本身当成模型失败。
            info['evidence_id']=hashlib.sha256(json.dumps(info,sort_keys=True).encode()).hexdigest()
            key=prefix+task;target=output/'tasks'/key;rd=target/'runs'/contestant.replace('/','_');(rd/'output').mkdir(parents=True)
            (target/'brief.txt').write_text(tasks[task]['prompt'])
            if present:
                case=json.loads(inside(source/'review',cases[task]['url'].lstrip('/')).read_text())
                doc={'schema_version':1,'answer':answer.read_text(),'checklist':case['checklist'],'evidence':evidence(trial)}
                (rd/'output/review.json').write_text(json.dumps(doc,ensure_ascii=False))
            result={'outcome':row['state'],'detail':'; '.join(x for x in (status,reason,outcome.detail) if x),
                    'stats':{'source_trial_id':row['trial_id'],'source_task_id':task,'source_run':str(trial),'prompt_sha256':tasks[task]['prompt_sha256'],'checklist_version':review['checklist_version'],'import_source':info}}
            (rd/'outcome.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));grouped.setdefault(key,[]).append(contestant)
    if contestant_map is not None and used_identities!=set(contestant_map):raise ValueError('正式选手映射含本批未出现的身份')
    manifest['tasks']=[{'task_key':key,'runs_included':names} for key,names in sorted(grouped.items())]
    manifest['summary']={'classification_counts':dict(statuses),'artifact_counts':dict(artifacts),
                         'included_runs':sum(map(len,grouped.values())),'excluded_runs':len(manifest['excluded_runs'])}
    (output/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    return manifest
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--workspace',type=Path,action='append',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--batch',required=True);p.add_argument('--task-prefix',default='shopping-current-')
    p.add_argument('--contestant-map',type=Path,help='原始 model|harness 到已核定正式 model|harness 的完整映射')
    a=p.parse_args();m=prepare(a.source,a.workspace,a.output,a.batch,a.task_prefix,
                              json.loads(a.contestant_map.read_text()) if a.contestant_map else None)
    print(json.dumps(m['summary'],ensure_ascii=False));print(str(len(m['tasks']))+'题；排除明细见manifest.json；继续用import_sweep预览与导入')
