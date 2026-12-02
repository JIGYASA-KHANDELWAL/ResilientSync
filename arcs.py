"""Receiver-aware, non-destructive scheduling policies."""
import json, math, re
from datetime import datetime, timezone
from network_simulator import operation_size, capacity_bytes

POLICIES = ('FIFO', 'Rule-based', 'Urgency-only', 'ARCS')

def rule_score(text):
    text = text.casefold()
    if re.search(r'\b(unconscious|trapped|critical|immediate|urgent|bleeding|collapsed)\b', text): return 1.0
    if re.search(r'\b(low|shortage|maintenance|needed|repair)\b', text): return .5
    return 0.0

def priority_score(u,c,a,r,size,capacity):
    if size <= 0 or capacity < 0 or any(not 0 <= v <= 1 for v in (u,c,a,r)):
        raise ValueError('Invalid priority features')
    scarce = min(1., 2048/max(1,capacity))
    return ((.5+.15*scarce)*u+.2*c+.15*a+(.15-.15*scarce)*(1-r))/(size/512)**(.25+.5*scarce)

def age_score(op, now):
    stamp=datetime.fromisoformat(op['created_at'].replace('Z','+00:00'))
    if stamp.tzinfo is None: stamp=stamp.replace(tzinfo=timezone.utc)
    return min(1.,max(0.,(now-stamp).total_seconds()/86400))

def rank_operations(pending, receiver_records, policy, capacity, *, urgency=None, encoder=None, nli=None, now=None):
    if policy not in POLICIES: raise ValueError('Unknown policy')
    if not pending: return [], []
    if policy=='FIFO': return list(pending), []
    rows=[json.loads(o['payload']) for o in pending]
    texts=[r['description'] for r in rows]
    if policy=='Rule-based': us=[rule_score(t) for t in texts]
    else:
        if urgency is None:
            from priority_model import predict_urgency as urgency
        us=[p['urgency_score'] for p in urgency(texts)]
    if len(us)!=len(rows) or any(not 0<=u<=1 for u in us): raise ValueError('Invalid urgency scores')
    rs=[0.]*len(rows); cs=[0.]*len(rows)
    if policy=='ARCS' and receiver_records:
        import numpy as np
        from semantic_engine import normalize
        pairs=[(i,j) for i,a in enumerate(rows) for j,b in enumerate(receiver_records) if a['record_id']!=b['record_id'] and all(normalize(a[k])==normalize(b[k]) for k in ('category','location'))]
        if pairs:
            if encoder is None:
                from semantic_engine import embeddings as encoder
            if nli is None:
                from conflict_detector import contradiction_scores as nli
            vec=np.asarray(encoder(texts+[r['description'] for r in receiver_records]))
            if vec.ndim!=2 or len(vec)!=len(rows)+len(receiver_records) or not np.isfinite(vec).all(): raise ValueError('Invalid embeddings')
            norms=np.linalg.norm(vec,axis=1)
            if (norms==0).any(): raise ValueError('Zero embedding')
            vec=vec/norms[:,None]
            p=[(texts[i],receiver_records[j]['description']) for i,j in pairs]
            scores=list(nli(p+[(b,a) for a,b in p]))
            if len(scores)!=2*len(p) or any(not 0<=s<=1 for s in scores): raise ValueError('Invalid NLI scores')
            for k,(i,j) in enumerate(pairs):
                c=max(scores[k],scores[k+len(p)])
                cs[i]=max(cs[i],c)
                rs[i]=max(rs[i],float(np.clip(vec[i]@vec[len(rows)+j],0,1))*(1-c))
    now=now or datetime.now(timezone.utc)
    details=[]
    for i,op in enumerate(pending):
        size=operation_size(op); a=age_score(op,now)
        score=priority_score(us[i],cs[i],a,rs[i],size,capacity) if policy=='ARCS' else us[i]
        details.append(dict(operation_id=op['operation_id'],description=texts[i],urgency=us[i],contradiction=cs[i],redundancy=rs[i],age=a,bytes=size,score=score))
    order=sorted(range(len(rows)),key=lambda i:-details[i]['score'])
    return [pending[i] for i in order],[details[i] for i in order]

def scheduled_sync(first,second,config,policy='FIFO',**models):
    from network_simulator import simulate_sync
    if policy not in POLICIES: raise ValueError('Unknown policy')
    details=[]
    def scheduler(pending, target, remaining):
        ordered, audit=rank_operations(pending,target.list_records(),policy,remaining,**models)
        details.extend(dict(row,target=target.device) for row in audit)
        return ordered
    result=simulate_sync(first,second,config,receiver_scheduler=scheduler,skip_oversize=policy!='FIFO')
    return dict(result,policy=policy,ranking=details)
