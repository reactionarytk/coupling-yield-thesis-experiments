"""Real Flower SecAgg+ crypto in a single-process message transport."""
import copy, importlib, json, time
from pathlib import Path
from types import SimpleNamespace
from private_calibration import server_predictions, choose_on_public_validation
import numpy as np
import flwr
from flwr.common import Context,RecordDict,ConfigRecord,Message,FitIns,FitRes,Status,Code,ndarrays_to_parameters,parameters_to_ndarrays
from flwr.common import recorddict_compat as compat
from flwr.server.compat.legacy_context import LegacyContext
from flwr.server.workflow import SecAggPlusWorkflow
from flwr.client.mod import secaggplus_mod
from flwr.common.secure_aggregation.secaggplus_constants import RECORD_KEY_CONFIGS,Key,Stage
from flwr.common.secure_aggregation.quantization import dequantize

HERE=Path(__file__).resolve().parent;OUT=HERE/'results_ch5'
fixture=dict(np.load(OUT/'secagg_fixture.npz'))
vectors=fixture['client_dp_queries'];assert vectors.shape==(4,122)
public_labels=np.load(OUT/'random6_strong_shift/public_evaluation.npz')['y_public']
CLIP=4096.;QUANT=2**24
assert np.max(abs(vectors))<CLIP

def context(nid):return Context(run_id=1,node_id=nid,node_config={},state=RecordDict(),run_config={})
def run(drops):
    contexts={i:context(i) for i in range(1,5)};quantized={};stages=[];uploads=[];active=[None]
    module=importlib.import_module('flwr.client.mod.secure_aggregation.secaggplus_mod');original=module.quantize
    def wrap(*args,**kwargs):
        result=original(*args,**kwargs);quantized[active[0]]=copy.deepcopy(result);return result
    module.quantize=wrap
    class Strategy:
        result=None
        def configure_fit(self,r,p,m):return [(SimpleNamespace(node_id=i),FitIns(p,{})) for i in range(1,5)]
        def aggregate_fit(self,r,results,failures):
            self.result=parameters_to_ndarrays(results[0][1].parameters)[0]
            return results[0][1].parameters,{}
    strategy=Strategy();server=LegacyContext(context(0),strategy=strategy,client_manager=SimpleNamespace(num_available=lambda:4))
    server.state.config_records['config']=ConfigRecord({'current_round':1})
    server.state.array_records['parameters']=compat.parameters_to_arrayrecord(ndarrays_to_parameters([np.zeros(122)]),True)
    class Grid:
        def send_and_receive(self,messages,timeout=None):
            replies=[];stage=None
            for message in messages:
                message=copy.deepcopy(message);nid=message.metadata.dst_node_id
                stage=message.content.config_records[RECORD_KEY_CONFIGS][Key.STAGE]
                if stage in (Stage.COLLECT_MASKED_VECTORS,Stage.UNMASK) and nid in drops:continue
                active[0]=nid
                def fit(msg,ctx):
                    res=FitRes(Status(Code.OK,''),ndarrays_to_parameters([vectors[nid-1].copy()]),1,{})
                    return Message(compat.fitres_to_recorddict(res,True),reply_to=msg)
                reply=secaggplus_mod(message,contexts[nid],fit)
                if stage==Stage.COLLECT_MASKED_VECTORS:
                    uploads.append(sum(len(a) for a in reply.content.array_records.values()))
                replies.append(reply)
            stages.append(dict(stage=stage,replies=len(replies)));return replies
    workflow=SecAggPlusWorkflow(4,3,max_weight=1.,clipping_range=CLIP,quantization_range=QUANT,modulus_range=2**31)
    start=time.time()
    try:workflow(Grid(),server)
    finally:module.quantize=original
    report=dict(dropped_clients=sorted(drops),success=strategy.result is not None,stages=stages,clear_parameter_arrays_uploaded=uploads,seconds=time.time()-start)
    if strategy.result is not None:
        ids=sorted(quantized);n=len(ids)
        qref=np.mean([dequantize(q,CLIP,QUANT)[0] for q in quantized.values()],axis=0)
        plain=np.sum([vectors[i-1] for i in ids],axis=0);actual=strategy.result*n
        def pred(query):
            keys=[tuple(x) for x in fixture['keys']];parent={}
            for i,(pair,solvent) in enumerate(keys):
                b,l=pair.split('|')
                for key in [('global',),('solvent',solvent),('boryl',b,solvent),('leaving',l,solvent)]:
                    parent.setdefault(key,[]).append(i)
            parent={k:np.array(v) for k,v in parent.items()}
            L=len(keys)+1
            pp=server_predictions(fixture['public_prediction'],fixture['cats_evaluation'],query[:L],query[L:],
                float(fixture['R']),keys,parent,fixture['public_prob'],int(fixture['public_train_n']),
                int(fixture['n_ref_public']),float(fixture['sigma']),n)
            _,selected=choose_on_public_validation(pp,public_labels,int(fixture['npv']))
            pp['public_selected']=selected
            return pp
        pa,pb=pred(actual),pred(plain);npv=int(fixture['npv']);errors={}
        for method in pa:
            errors[method]=float(100*np.max(abs(pa[method][npv:]-pb[method][npv:])))
        report.update(active_clients=ids,active_noise_sd=float(fixture['sigma'])*np.sqrt(2*n),
            max_error_vs_same_quantized_mean=float(np.max(abs(strategy.result-qref))),
            max_sum_quantization_error=float(np.max(abs(actual-plain))),prediction_errors_pp=errors,
            public_server_input_has_private_categories=False,
            secure_role_backoff_mae=float(100*np.mean(abs(pa['role_backoff'][npv:]-fixture['y_test']))),
            plain_role_backoff_mae=float(100*np.mean(abs(pb['role_backoff'][npv:]-fixture['y_test']))))
        assert report['max_error_vs_same_quantized_mean']<1e-9
        assert max(errors.values())<.01
        assert not any(uploads)
    return report

reports=[run(set()),run({4}),run({3,4})]
assert reports[0]['success'] and reports[1]['success'] and not reports[2]['success']
out=dict(framework='Flower '+flwr.__version__,dimension=122,clients=4,threshold=3,
         clipping_range=CLIP,quantization_range=QUANT,fitres_num_examples=1,
         aggregate='Flower returns equal-weight mean; multiplied by active client count to recover sum',
         scope='single-process in-memory messages with real Flower cryptography; no multi-machine/TLS or adversarial security validation',
         source='actual noisy client vectors from random6 strong shift epsilon2 repeat0',results=reports)
(OUT/'secure_final_pipeline.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(out,ensure_ascii=False,indent=2))
