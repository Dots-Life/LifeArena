import json
from pathlib import Path

import pytest
from test_import_sweep import sweep
from test_panel_api import client, seed_pair
from test_panel_store import hand_out
from test_panel_tracks import publish

def test_shopping_import_vote_export(tmp_path, monkeypatch):
    package=tmp_path/'package';rd=package/'tasks/shopping-test/runs'
    (rd.parent).mkdir(parents=True)
    (rd.parent/'brief.txt').write_text('测试输入-SH')
    names=['model-a__claude-code','model-b__claude-code']
    for name in names:
        p=rd/name;(p/'output').mkdir(parents=True)
        (p/'output/review.json').write_text(json.dumps({'schema_version':1,'answer':'建议与未知项','checklist':{'items':[]},'evidence':{'steps':[]}}))
        (p/'outcome.json').write_text(json.dumps({'outcome':'completed'}))
    (package/'manifest.json').write_text(json.dumps({'batch':'shopping-test','tasks':[{'task_key':'shopping-test','runs_included':names}]}))
    data=tmp_path/'data';args=['--package',str(package),'--data',str(data),'--domain','shopping']
    assert sweep.main(args)==0 and not data.exists()
    assert sweep.main(args+['--apply'])==0
    _,panel,_,http=client(data,monkeypatch)
    assert panel.domains['shopping'].label == '电商'
    publish(panel,'shopping','shopping-test')
    with http:
        pair=http.get('/api/panel/next').json()
        assert not pair['done']
        assert 'model-a' not in json.dumps(pair) and 'model-b' not in json.dumps(pair)
        for side in ['left','right']:
            response=http.get('/api/panel/runs/'+pair[side]['run_id']+'/artifact')
            assert response.status_code==200 and response.json()['answer']=='建议与未知项'
        vote=http.post('/api/panel/vote',json={'assignment_id':pair['assignment_id'],'choice':'left','comment':'合成接入测试，不是真人评价'})
        assert vote.status_code==200
        exported=http.get('/api/panel/export').json()
        assert exported['count']==1
        assert http.get('/api/panel/next').json()['done']
    assert sweep.main(args+['--apply'])==0
    assert len(panel.runs())==2 and len(panel.export_rows())==1


def test_current_evidence_uses_recorded_images(tmp_path):
    import sys, base64
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/panel'))
    from prepare_shopping_results import evidence
    trial=tmp_path/'trial';(trial/'agent').mkdir(parents=True)
    image=base64.b64encode(b'preserved image bytes').decode()
    raw={'content':[{'type':'text','text':'id: sku-a1\n名称: 测试'}, {'type':'image','source':{'type':'base64','media_type':'image/png','data':image}}]}
    trajectory={'steps':[{'tool_calls':[{'tool_call_id':'call1','function_name':'mcp__shopping__fetch_product','arguments':{}}], 'observation':{'results':[{'source_call_id':'call1','extra':{'tool_result_metadata':{'raw_tool_result':raw}}}]}}]}
    (trial/'agent/trajectory.json').write_text(json.dumps(trajectory))
    import hashlib
    tools=trial/'agent/shopping-tools';(tools/'tool-events').mkdir(parents=True);(tools/'original-images').mkdir()
    original=b'full resolution original';(tools/'original-images/example.png').write_bytes(original)
    receipt={'images':[{'sha256':hashlib.sha256(b'preserved image bytes').hexdigest(),'original_path':'/root/life-mcp-example/shopping/logs/original-images/example.png'}]}
    (tools/'tool-events/1.json').write_text(json.dumps(receipt))
    output=evidence(trial);parts=output['steps'][0]['ecom']['calls'][0]['parts']
    assert parts[0]['text']==raw['content'][0]['text']
    assert parts[1]['src']=='data:image/png;base64,'+base64.b64encode(original).decode()
    assert 'tool_call_id' not in json.dumps(output)


@pytest.fixture
def shopping_results(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts/panel'))
    import prepare_shopping_results
    return prepare_shopping_results


def _shopping_source(root, ids=('agent-0001',)):
    import hashlib
    source=root/'source';(source/'agent').mkdir(parents=True);(source/'review').mkdir()
    tasks=[];cases=[]
    for task in ids:
        prompt='合成电商题面 '+task
        record={'id':task,'prompt':prompt,'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest()}
        tasks.append(record);cases.append({**record,'url':'/'+task+'.json'})
        (source/'review'/f'{task}.json').write_text(json.dumps({'checklist':{'items':[]}}))
    (source/'agent/tasks.jsonl').write_text('\n'.join(map(json.dumps,tasks)))
    (source/'review/dataset.json').write_text(json.dumps({'checklist_version':'synthetic-v1','tasks':cases}))
    return source


def _shopping_workspace(root, source, *, model='raw-model', answer='合成答案', state='completed',
                        exception_type=None, terminal='completed', message='', reward=True, ended=True):
    workspace=root/'workspace';(workspace/'jobs/dataset').mkdir(parents=True)
    rows=[]
    for task in map(json.loads,(source/'agent/tasks.jsonl').read_text().splitlines()):
        trial=workspace/'trials'/task['id'];(trial/'agent').mkdir(parents=True)
        identity={'task_id':task['id'],'model':{'name':model},'harness':'claude-code'}
        row={'identity':identity,'trial_id':task['id']+'-trial','trial_dir':str(trial),'state':state,'repeat_index':0}
        (trial/'execution-manifest.json').write_text(json.dumps({'task_id':task['id'],'trial_id':row['trial_id'],'domain':'shopping','identity':identity}))
        frozen=workspace/'tasks'/task['id'];frozen.mkdir(parents=True)
        (frozen/'arena_task.json').write_text(json.dumps({'brief':task['prompt']}))
        (trial/'config.json').write_text(json.dumps({'task':{'path':str(frozen)}}))
        info={'exception_type':exception_type,'exception_message':'synthetic exception'} if exception_type else None
        row['exception_info']=info
        (trial/'result.json').write_text(json.dumps({'exception_info':info}))
        event={'type':'result','terminal_reason':terminal,'result':message} if terminal else {'type':'assistant'}
        (trial/'agent/claude-code.txt').write_text(json.dumps(event,separators=(',',':'))+'\n')
        (trial/'agent/trajectory.json').write_text(json.dumps({'steps':[]}))
        if reward:
            (trial/'verifier').mkdir();(trial/'verifier/reward.json').write_text('{}')
        if ended:
            (trial/'events').mkdir();(trial/'events/end.json').write_text(json.dumps({'event':'end','trial_id':row['trial_id']}))
        if answer is not None:
            (trial/'artifacts/output').mkdir(parents=True);(trial/'artifacts/output/answer.md').write_text(answer)
        rows.append(row)
    (workspace/'jobs/dataset/results.jsonl').write_text('\n'.join(map(json.dumps,rows)))
    return workspace


def _prepare_current(module, source, workspaces, output):
    return module.prepare(source,workspaces,output,'shopping-current-v1','shopping-current-')


@pytest.mark.parametrize('ids',[('agent-0001','agent-0099'),tuple(f'agent-{i:04d}' for i in range(1,121,2))])
def test_current_native_answers_preserve_ids_models_and_original_bytes(tmp_path, shopping_results, ids):
    source=_shopping_source(tmp_path,ids)
    workspace=_shopping_workspace(tmp_path,source)
    before={p:p.read_bytes() for root in (source,workspace) for p in root.rglob('*') if p.is_file()}
    output=tmp_path/'package';manifest=_prepare_current(shopping_results,source,[workspace],output)
    assert manifest['batch']=='shopping-current-v1'
    assert manifest['tasks']==[{'task_key':'shopping-current-'+task,'runs_included':['raw-model__claude-code']}
                               for task in ids]
    assert manifest['summary']=={'classification_counts':{'success':len(ids)},'artifact_counts':{'present':len(ids),'missing_or_empty':0},'included_runs':len(ids),'excluded_runs':0}
    for task in manifest['tasks']:
        run=output/'tasks'/task['task_key']/'runs/raw-model__claude-code'
        result=json.loads((run/'outcome.json').read_text())
        assert result['outcome']=='completed'
        assert result['stats']['import_source']['status']=='success'
        assert result['stats']['import_source']['no_artifact'] is False
        assert json.loads((run/'output/review.json').read_text())=={
            'schema_version':1,'answer':'合成答案','checklist':{'items':[]},'evidence':{'steps':[]}}
    assert json.loads((output/'manifest.json').read_text())==manifest
    assert all(p.read_bytes()==content for p,content in before.items())
    assert {p for root in (source,workspace) for p in root.rglob('*') if p.is_file()}==set(before)


def test_current_canonical_identity_keeps_source_evidence(tmp_path, shopping_results):
    source=_shopping_source(tmp_path)
    workspace=_shopping_workspace(tmp_path,source,answer=None)
    before={p:p.read_bytes() for root in (source,workspace) for p in root.rglob('*') if p.is_file()}
    mapping={'raw-model|claude-code':'official-model-medium|claude-code'}
    output=tmp_path/'package'
    manifest=shopping_results.prepare(source,[workspace],output,'shopping-current-v1','shopping-current-',mapping)
    assert manifest['contestant_map']==mapping
    assert manifest['tasks'][0]['runs_included']==['official-model-medium__claude-code']
    result=json.loads((output/'tasks/shopping-current-agent-0001/runs/official-model-medium__claude-code/outcome.json').read_text())
    info=result['stats']['import_source']
    original=json.loads((workspace/'jobs/dataset/results.jsonl').read_text())
    assert info['source_identity']==original['identity']
    assert info['exception_info']==original['exception_info']
    assert result['outcome']==info['outcome']==original['state']
    assert info['status']=='fail-model' and info['no_artifact']
    assert all(p.read_bytes()==content for p,content in before.items())


@pytest.mark.parametrize('mapping,error',[
    ({},'不在正式身份映射'),
    ({'raw-model|claude-code':'official|claude-code','unused|claude-code':'unused|claude-code'},'未出现'),
    ({'raw-model|claude-code':'official|claude-code','other|claude-code':'official|claude-code'},'一一对应'),
    ({'raw-model|claude-code':'official|codex'},'变更 harness'),
    ({'raw-model|claude-code':[]},'完整 model\\|harness'),
    ({'raw-model|claude-code':'official'},'完整 model\\|harness'),
    ([], '一一对应'),
])
def test_current_rejects_invalid_canonical_identity_maps(tmp_path,shopping_results,mapping,error):
    source=_shopping_source(tmp_path)
    workspace=_shopping_workspace(tmp_path,source)
    with pytest.raises(ValueError,match=error):
        shopping_results.prepare(source,[workspace],tmp_path/'package','shopping-current-v1','shopping-current-',mapping)


@pytest.mark.parametrize('answer,exception_type,terminal,reward,state,reason',[
    (None,None,'completed',True,'completed','not_delivered'),
    ('',None,'completed',True,'completed','not_delivered'),
    (None,'AgentTimeoutError',None,False,'failed','timeout'),
    (None,'NonZeroAgentExitCodeError','max_turns',True,'failed','max_turns'),
])
def test_current_empty_model_failure_preserves_state_and_evidence(tmp_path,shopping_results,answer,exception_type,terminal,reward,state,reason):
    import hashlib
    from life_arena.webapp.panel import PanelStore
    source=_shopping_source(tmp_path)
    empty=_shopping_workspace(tmp_path/'empty',source,model='empty',answer=answer,
                              exception_type=exception_type,terminal=terminal,reward=reward,state=state)
    delivered=_shopping_workspace(tmp_path/'delivered',source,model='delivered')
    output=tmp_path/'package';manifest=_prepare_current(shopping_results,source,[empty,delivered],output)
    assert manifest['summary']['classification_counts']=={'fail-model':1,'success':1}
    assert manifest['summary']['artifact_counts']=={'present':1,'missing_or_empty':1}
    run=output/'tasks/shopping-current-agent-0001/runs/empty__claude-code'
    result=json.loads((run/'outcome.json').read_text());info=result['stats']['import_source']
    assert result['outcome']==state and info['outcome']==state
    assert info['status']=='fail-model' and info['reason']==reason and info['no_artifact'] is True
    assert info['exception_info']==json.loads((empty/'jobs/dataset/results.jsonl').read_text())['exception_info']
    payload={k:v for k,v in info.items() if k!='evidence_id'}
    assert info['evidence_id']==hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
    assert not (run/'output/review.json').exists()
    data=tmp_path/'synthetic-panel'
    assert sweep.main(['--package',str(output),'--data',str(data),'--domain','shopping','--apply'])==0
    panel=PanelStore.read_only(data/'arena.sqlite3')
    failed=next(r for r in panel.runs() if r.model=='empty')
    assert failed.outcome==state and failed.status=='failed' and not failed.delivered
    artifact=next(a for a in panel.manifest()['artifacts'] if a['id']==failed.run_id)
    if state=='failed':
        # 现有规划器不接受这个原始状态；转换不得替它修改可评规则或抹掉原状态。
        assert not failed.votable and 'model_failure' not in artifact
        assert failed.stats['import_source']==info
    else:
        assert artifact['model_failure']=={'reason':reason,'evidence_id':info['evidence_id']}


@pytest.mark.parametrize('answer',[None,'残留的合成答案'])
@pytest.mark.parametrize('terminal,message,exception_type,status,reason',[
    ('api_error','502 Error when parsing request','UnknownApiError','fail-platform','gateway_body_limit'),
    ('api_error','502 upstream 429','UnknownApiError','fail-infra','rate_limited'),
    ('api_error','400 Bad Request','UnknownApiError','fail-unknown','upstream_rejected'),
    ('api_error','synthetic unknown API error','UnknownApiError','fail-unknown','api_error'),
    (None,'','NonZeroAgentExitCodeError','fail-unknown','agent_exited_early'),
])
def test_current_excludes_unstable_results_even_with_answers(tmp_path,shopping_results,answer,terminal,message,exception_type,status,reason):
    source=_shopping_source(tmp_path)
    workspace=_shopping_workspace(tmp_path,source,answer=answer,state='failed',
                                  terminal=terminal,message=message,exception_type=exception_type)
    output=tmp_path/'package';manifest=_prepare_current(shopping_results,source,[workspace],output)
    assert manifest['tasks']==[] and not (output/'tasks').exists()
    assert manifest['summary']=={'classification_counts':{status:1},
        'artifact_counts':{'present':int(answer is not None),'missing_or_empty':int(answer is None)},
        'included_runs':0,'excluded_runs':1}
    [excluded]=manifest['excluded_runs']
    assert excluded['task_id']=='agent-0001' and excluded['contestant']=='raw-model__claude-code'
    assert excluded['status']==status and excluded['reason']==reason
    assert excluded['outcome']=='failed' and excluded['no_artifact']==(answer is None)
    assert excluded['source_run']==str(workspace/'trials/agent-0001')
    assert excluded['exception_info']==json.loads((workspace/'jobs/dataset/results.jsonl').read_text())['exception_info']


def test_current_excluded_infra_failure_does_not_require_task_config(tmp_path,shopping_results):
    source=_shopping_source(tmp_path)
    workspace=_shopping_workspace(tmp_path,source,answer=None,state='failed',
                                  exception_type='SandboxReadyTimeoutException',terminal=None,reward=False)
    (workspace/'trials/agent-0001/config.json').unlink()
    manifest=_prepare_current(shopping_results,source,[workspace],tmp_path/'package')
    assert manifest['tasks']==[]
    assert manifest['excluded_runs'][0]['status']=='fail-infra'
    assert manifest['excluded_runs'][0]['reason']=='sandbox_not_started'


def test_current_budget_failure_with_answer_is_not_success_or_empty(tmp_path,shopping_results):
    source=_shopping_source(tmp_path)
    workspace=_shopping_workspace(tmp_path,source,exception_type='AgentTimeoutError',terminal=None,state='failed')
    output=tmp_path/'package';manifest=_prepare_current(shopping_results,source,[workspace],output)
    assert manifest['summary']['classification_counts']=={'fail-model':1}
    run=output/'tasks/shopping-current-agent-0001/runs/raw-model__claude-code'
    info=json.loads((run/'outcome.json').read_text())['stats']['import_source']
    assert info['reason']=='timeout' and info['no_artifact'] is False
    assert (run/'output/review.json').is_file()


@pytest.mark.parametrize('incomplete',[False,True])
def test_current_unfinished_answer_is_excluded_without_classification(tmp_path,shopping_results,monkeypatch,incomplete):
    source=_shopping_source(tmp_path);workspace=_shopping_workspace(tmp_path,source,ended=False)
    if incomplete:
        for path in ('config.json','result.json','agent/trajectory.json'):
            (workspace/'trials/agent-0001'/path).unlink()
    monkeypatch.setattr(shopping_results.trial_outcome,'classify',lambda *a:pytest.fail('未结束 trial 不分类'))
    manifest=_prepare_current(shopping_results,source,[workspace],tmp_path/'package')
    assert manifest['tasks']==[]
    assert manifest['excluded_runs'][0]['reason']=='trial_not_ended'
    assert manifest['summary']['classification_counts']=={'unfinished':1}


@pytest.mark.parametrize('location,field,value,expected',[
    ('agent/tasks.jsonl','prompt','变更后的题面','固定题包题面校验失败'),
    ('agent/tasks.jsonl','prompt_sha256','bad-hash','固定题包题面校验失败'),
    ('review/dataset.json','prompt','变更后的评审题面','固定题包题面校验失败'),
    ('review/dataset.json','id','agent-0099','题单不一致'),
    ('tasks/agent-0001/arena_task.json','brief','变更后的运行题面','运行题面与固定题包不一致'),
    ('trials/agent-0001/execution-manifest.json','task_id','agent-0099','trial题号不匹配'),
    ('trials/agent-0001/execution-manifest.json','trial_id','other-trial','trial ID不匹配'),
    ('trials/agent-0001/execution-manifest.json','identity',
     {'task_id':'agent-0001','model':{'name':'other-model'},'harness':'claude-code'},'trial运行身份不匹配'),
    ('trials/agent-0001/execution-manifest.json','identity',
     {'task_id':'agent-0001','model':{'name':'raw-model'},'harness':'codex'},'trial运行身份不匹配'),
    ('trials/agent-0001/execution-manifest.json','domain','travel_planning','不是原生电商'),
])
def test_current_validates_source_and_frozen_task(tmp_path,shopping_results,location,field,value,expected):
    source=_shopping_source(tmp_path);workspace=_shopping_workspace(tmp_path,source)
    path=(source if location.startswith(('agent/','review/')) else workspace)/location
    doc=json.loads(path.read_text());record=doc['tasks'][0] if location=='review/dataset.json' else doc
    record[field]=value;path.write_text(json.dumps(doc))
    with pytest.raises(ValueError,match=expected):
        _prepare_current(shopping_results,source,[workspace],tmp_path/'package')
    assert not (tmp_path/'package/manifest.json').exists()


def test_current_cli_runs_without_installed_arena_or_pythonpath(tmp_path):
    import os, subprocess, sys
    source=_shopping_source(tmp_path);workspace=_shopping_workspace(tmp_path,source)
    script=Path(__file__).resolve().parents[1]/'scripts/panel/prepare_shopping_results.py'
    output=tmp_path/'package'
    result=subprocess.run([sys.executable,str(script),'--source',str(source),'--workspace',str(workspace),
                           '--output',str(output),'--batch','shopping-current-v1'],
                          cwd=tmp_path,env={k:v for k,v in os.environ.items() if k!='PYTHONPATH'},
                          capture_output=True,text=True,check=True)
    assert json.loads(result.stdout.splitlines()[0])['classification_counts']=={'success':1}
    manifest=json.loads((output/'manifest.json').read_text())
    assert manifest['batch']=='shopping-current-v1'
    assert manifest['tasks'][0]['task_key']=='shopping-current-agent-0001'
    assert '合成答案' not in result.stdout


@pytest.mark.parametrize('path',['agent/trajectory.json','result.json'])
def test_current_corrupt_native_records_raise(tmp_path,shopping_results,path):
    source=_shopping_source(tmp_path);workspace=_shopping_workspace(tmp_path,source)
    (workspace/'trials/agent-0001'/path).write_text('not JSON')
    with pytest.raises(json.JSONDecodeError):
        _prepare_current(shopping_results,source,[workspace],tmp_path/'package')
    assert not (tmp_path/'package/manifest.json').exists()


def test_checks_are_owned_run_bound_optional_and_persisted(tmp_path, monkeypatch):
    _, panel, _, http = client(tmp_path, monkeypatch)
    seed_pair(panel, tmp_path)
    hand_out(panel, "local")
    with http:
        pair = http.get("/api/panel/next").json()
        key = pair["assignment_id"]
        left, right = pair["left"]["run_id"], pair["right"]["run_id"]
        url = "/api/panel/checks/" + key
        assert http.get(url).json()["marks"] == {}
        assert http.put(url, json={"marks": {"other-run": {"C01": "pass"}}}).status_code == 400
        assert http.put(url, json={"marks": {left: {"C01": "bad"}}}).status_code == 400
        assert http.put(url, json={}).status_code == 400
        marks = {left: {"C01": "fail"}, right: {"C01": "unknown"}}
        assert http.put(url, json={"marks": marks}).status_code == 200
        assert http.get(url).json()["marks"] == marks
        with pytest.raises(KeyError):
            panel.review_checks(key, "another-reviewer")
        assert http.get("/api/panel/admin/check-summary").json()["rows"] == []
        response = http.post("/api/panel/vote", json={
            "assignment_id": key, "choice": "tie", "comment": "合成测试理由"})
        assert response.status_code == 200
        assert http.put(url, json={"marks": {}}).status_code == 400
        rows = http.get("/api/panel/admin/check-summary").json()["rows"]
        assert sum(r["checked"] for r in rows) == 2
        assert sum(r["pass"] for r in rows) == 0
        assert sum(r["fail"] for r in rows) == 1
        assert sum(r["unknown"] for r in rows) == 1
        assert len(panel.export_rows()) == 1
        assert all(r["ties"] == 1 for r in panel.leaderboard(domain="video_edit")["rows"])
