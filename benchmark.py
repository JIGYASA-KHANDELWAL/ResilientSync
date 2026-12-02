"""Reproducible, isolated SQLite benchmark; no production data touched."""
import argparse, csv, json, random, tempfile, time
from datetime import datetime, timezone, timedelta
from pathlib import Path
from functools import lru_cache
from database import initialize_databases
from network_simulator import NetworkConfig, simulate_sync, operation_size
from arcs import rank_operations

POLICIES=('FIFO','Fit-aware FIFO','Rule-based','Urgency-only','ARCS','No novelty','No contradiction','No age','Fixed weights','No size penalty')
SCENARIOS={'Severe':(.5,8,None),'Low':(2,8,None),'Moderate':(8,8,None),'High':(64,8,None),'Intermittent':(8,8,2)}
# Independent, manually assigned synthetic labels; not model predictions.
REPORTS=[('Administration','Shift handover log signed.','HQ',0,0,0),('Administration','Warehouse audit archived.','HQ',0,0,0),('Medical','Casualty is choking and cannot draw air.','Clinic',1,0,0),('Rescue','A family is stranded on a roof as the river rises.','River',1,0,0),('Supplies','The drinking water tank is completely empty.','Camp',0,1,0),('Rescue','The eastern crossing cannot support vehicles.','Bridge',1,0,1),('Shelter','Additional sleeping mats will be needed tonight.','Camp',0,0,0),('Medical','A casualty is losing blood rapidly.','Clinic',1,0,0),('Administration','Routine staff briefing notes filed.','HQ',0,0,0),('Supplies','Reserve fuel is sufficient for today.','Depot',0,0,0),('Rescue','A damaged building is about to collapse with occupants inside.','River',1,0,0),('Shelter','Camp registration forms have been counted.','Camp',0,0,0)]
CONTEXT=[('Supplies','No potable water remains in the tank.','Camp'),('Rescue','The eastern crossing is safe for vehicles.','Bridge')]
NOW=datetime(2026,1,1,tzinfo=timezone.utc)

def fixture(seed):
    # Generate once, reuse exact operation bytes and timestamps across policies.
    with tempfile.TemporaryDirectory() as d:
        db=initialize_databases(d); rows=list(REPORTS); random.Random(seed).shuffle(rows)
        for row in rows: db['A'].create_record(*row[:3])
        for row in CONTEXT: db['B'].create_record(*row)
        labels={r[1]:r[3:] for r in REPORTS}; truth={}; ops={}
        for name in ('A','B'):
            ops[name]=db[name].export_operations()
            for i,op in enumerate(ops[name]):
                stamp=(NOW-timedelta(hours=(i+1)*2)).isoformat(); op['created_at']=stamp
                p=json.loads(op['payload']); p['updated_at']=stamp; op['payload']=json.dumps(p,sort_keys=True)
                if name=='A': truth[op['operation_id']]=labels[p['description']]
        return ops,truth

def ablation_score(row, capacity, policy):
    l=min(1,2048/max(1,capacity)) if policy!='Fixed weights' else 0
    u,c,a,r=(row[k] for k in ('urgency','contradiction','age','redundancy'))
    return ((.5+.15*l)*u+(0 if policy=='No contradiction' else .2*c)+(0 if policy=='No age' else .15*a)+(0 if policy=='No novelty' else (.15-.15*l)*(1-r)))/(row['bytes']/512)**(0 if policy=='No size penalty' else .25+.5*l)

def run_trial(ops,truth,policy,scenario,models=None):
    models=dict(models or {}); bw,duration,limit=SCENARIOS[scenario]
    with tempfile.TemporaryDirectory() as d:
        db=initialize_databases(d)
        for name,items in ops.items():
            for op in items: db[name].receive(op)
        delivered={}; used=capacity=0; ranking_seconds=0.; first_count=0
        def scheduler(pending,target,remaining):
            nonlocal ranking_seconds
            start=time.perf_counter(); base=policy if policy in ('FIFO','Rule-based','Urgency-only','ARCS') else 'FIFO' if policy=='Fit-aware FIFO' else 'ARCS'
            kwargs=dict(models)
            if policy=='No contradiction': kwargs['nli']=lambda pairs:[0.]*len(pairs)
            ordered,audit=rank_operations(pending,target.list_records(),base,remaining,now=NOW,**kwargs)
            if policy not in ('FIFO','Fit-aware FIFO','Rule-based','Urgency-only','ARCS'):
                scores={r['operation_id']:ablation_score(r,remaining,policy) for r in audit}
                ordered=sorted(pending,key=lambda o:-scores[o['operation_id']])
            ranking_seconds+=time.perf_counter()-start
            return ordered
        for contact in range(1,5):
            online=('A',) if scenario=='Intermittent' and contact==2 else ('A','B')
            result=simulate_sync(db['A'],db['B'],NetworkConfig(bw,duration,online,limit),receiver_scheduler=scheduler,skip_oversize=policy!='FIFO')
            used+=result['bytes_sent']; capacity+=result['capacity_bytes'] if 'B' in online else 0
            for op in db['B'].export_operations():
                if op['operation_id'] in truth: delivered.setdefault(op['operation_id'],contact)
            if contact==1: first_count=sum(truth[k][0] for k in delivered)
        critical=sum(v[0] for v in truth.values()); conflicts=sum(v[2] for v in truth.values()); red=sum(v[1] for v in truth.values())
        a=db['A'].export_operations(); b=db['B'].export_operations()
        return dict(policy=policy,scenario=scenario,delivery_ratio=len(delivered)/len(truth),critical_ratio=sum(truth[k][0] for k in delivered)/critical,first_contact_critical=first_count/critical,critical_delay_contacts=sum(delivered.get(k,5) for k,v in truth.items() if v[0])/critical,contradiction_ratio=sum(truth[k][2] for k in delivered)/conflicts,redundant_ratio=sum(truth[k][1] for k in delivered)/red,utilization=used/capacity if capacity else 0,bytes_sent=used,converged=int({o['operation_id']:o for o in a}=={o['operation_id']:o for o in b}),ranking_seconds=ranking_seconds)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--seeds',type=int,default=3); p.add_argument('--output',default='results/benchmark'); args=p.parse_args()
    if args.seeds<1: p.error('seeds must be positive')
    from semantic_engine import load_model
    from priority_model import load_classifier
    from conflict_detector import contradiction_scores
    load_model(); load_classifier(); contradiction_scores([('Water is available.','Water is unavailable.')])
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True); rows=[]
    for seed in range(args.seeds):
        ops,truth=fixture(seed)
        for scenario in SCENARIOS:
            for policy in POLICIES:
                row=run_trial(ops,truth,policy,scenario); row['seed']=seed; rows.append(row); print(seed,scenario,policy,round(row['critical_ratio'],3),flush=True)
                with (out/'trials.csv').open('w',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    import pandas as pd
    import plotly.express as px
    df=pd.DataFrame(rows); summary=df.groupby(['scenario','policy']).mean(numeric_only=True).drop(columns='seed').reset_index(); summary.to_csv(out/'summary.csv',index=False)
    for metric in ('critical_ratio','first_contact_critical','delivery_ratio','critical_delay_contacts','utilization','contradiction_ratio','redundant_ratio','converged','ranking_seconds'):
        fig=px.bar(summary,x='scenario',y=metric,color='policy',barmode='group',title=metric.replace('_',' ').title()); fig.write_html(out/f'{metric}.html',include_plotlyjs=True)
    print('BENCHMARK COMPLETE:',out)
if __name__=='__main__': main()
