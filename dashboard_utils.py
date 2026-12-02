from itertools import combinations
from network_simulator import capacity_bytes, missing_operations

DEMO = {
 'A': [('Administration','Daily attendance report completed.','Camp 1'),('Administration','Equipment inventory updated.','Camp 1'),('Medical','Patient stopped breathing and needs immediate assistance.','Camp 1'),('Rescue','People trapped beneath collapsed debris.','Camp 1'),('Supplies','Drinking water supplies exhausted.','Camp 1'),('Rescue','The evacuation bridge is unsafe for use.','Bridge 1')],
 'B': [('Supplies','No drinking water remains.','Camp 1'),('Rescue','The evacuation bridge is safe for use.','Bridge 1'),('Shelter','Shelter nearing capacity.','Camp 2')],
 'C': [('Medical','Patient recovered and returned home.','Camp 3'),('Supplies','Generator fuel running low.','Camp 3'),('Administration','Volunteer roster updated.','Camp 3')]
}

def seed_demo(devices):
    # Only seed an empty, explicitly selected demo workspace.
    if any(db.export_operations() for db in devices.values()):
        return 0
    for name, rows in DEMO.items():
        for category, description, location in rows:
            devices[name].create_record(category, description, location)
    return sum(map(len, DEMO.values()))

def snapshot(devices, online):
    return [dict(device=name, connected=name in online, records=len(db.list_records()), operations=len(db.export_operations())) for name,db in devices.items()]

def pair_status(devices, online):
    rows=[]
    for a,b in combinations(devices,2):
        ab=len(missing_operations(devices[a],devices[b])); ba=len(missing_operations(devices[b],devices[a]))
        rows.append(dict(first=a,second=b,forward=ab,reverse=ba,pending=ab+ba,connected=a in online and b in online))
    return rows

def utilization(result):
    cap=result['capacity_bytes']; used=result['bytes_sent']
    return 100*used/cap if cap else 0.0

def topology(rows,pairs):
    import plotly.graph_objects as go
    positions={'A':(0,1),'B':(2,1),'C':(1,0)}
    fig=go.Figure()
    for p in pairs:
        x,y=zip(positions[p['first']],positions[p['second']])
        fig.add_trace(go.Scatter(x=x,y=y,mode='lines',line=dict(color='#16a34a' if p['connected'] else '#94a3b8',dash='solid' if p['connected'] else 'dash',width=3),hoverinfo='skip',showlegend=False))
        fig.add_annotation(x=sum(x)/2,y=sum(y)/2,text=f"{p['pending']} pending",showarrow=False,bgcolor='white',font=dict(color='#334155'))
    for r in rows:
        x,y=positions[r['device']]
        fig.add_trace(go.Scatter(x=[x],y=[y],mode='markers+text',marker=dict(size=45,color='#2563eb' if r['connected'] else '#94a3b8'),text=[r['device']],textfont=dict(color='white',size=18),textposition='middle center',name=f"Device {r['device']}",hovertext=f"{r['records']} records; {r['operations']} operations",hoverinfo='text',showlegend=False))
    fig.update_layout(height=330,margin=dict(l=15,r=15,t=15,b=15),xaxis=dict(visible=False,range=[-.5,2.5]),yaxis=dict(visible=False,range=[-.4,1.4]),template='plotly_white')
    return fig
