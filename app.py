import streamlit as st
from database import CATEGORIES, initialize_databases
from network_simulator import NetworkConfig, simulate_sync
import json

st.set_page_config(page_title='ResilientSync', page_icon='🔄', layout='wide')
st.title('ResilientSync')
st.caption('Offline-first distributed intelligence | Research prototype')
from dashboard_utils import seed_demo, snapshot, pair_status, utilization, topology
from pathlib import Path
workspace = st.sidebar.radio('Workspace', ['Existing data', 'Isolated demo'])
if workspace == 'Isolated demo':
    devices = initialize_databases(Path('data') / 'demo')
    if st.sidebar.button('Load demonstration dataset'):
        count = seed_demo(devices)
        st.sidebar.success(f'{count} records created' if count else 'Demo workspace already contains operations.')
else:
    devices = initialize_databases()
for col, (name, db) in zip(st.columns(3), devices.items()):
    col.metric(f'Device {name}', len(db.list_records()))
    col.caption(f'{len(db.list_operations())} logged operations')
name = st.sidebar.selectbox('Active device', list(devices))
db = devices[name]
st.info(f'Device {name}: local replica. Transfers occur only when requested.')
peer = st.sidebar.selectbox('Synchronize with', [d for d in devices if d != name])
st.sidebar.subheader('Network simulator')
online = st.sidebar.multiselect('Connected devices', list(devices), default=list(devices))
bandwidth = st.sidebar.number_input('Bandwidth (kbps)', min_value=0.0, value=8.0)
duration = st.sidebar.number_input('Contact duration (seconds)', min_value=0.0, value=3.0)
interrupt = st.sidebar.checkbox('Simulate connection interruption')
limit = st.sidebar.number_input('Interrupt after operations', min_value=0, value=1, step=1) if interrupt else None
from arcs import POLICIES, scheduled_sync
policy = st.sidebar.selectbox('Scheduling policy', POLICIES)
if st.sidebar.button('Synchronize devices'):
    config = NetworkConfig(bandwidth, duration, tuple(online), limit)
    try:
        with st.spinner('Scheduling and synchronizing...'):
            st.session_state['sync_notice_'+workspace] = scheduled_sync(db, devices[peer], config, policy)
        st.rerun()
    except Exception as exc:
        st.error(f'Synchronization stopped: {exc}. Committed operations remain safe; retry with FIFO if needed.')
rows = snapshot(devices, online)
pairs = pair_status(devices, online)
st.subheader('Network overview')
for col, label, value in zip(st.columns(4), ['Connected devices','Replica operation copies','Unique operations','Contact capacity (B)'], [len(online),sum(r['operations'] for r in rows),len({o['operation_id'] for d in devices.values() for o in d.export_operations()}),int(bandwidth*1000*duration/8)]):
    col.metric(label,value)
left,right = st.columns(2)
with left:
    st.plotly_chart(topology(rows,pairs),use_container_width=True)
    st.caption('Links indicate simulated availability, not active transfers.')
with right:
    st.dataframe(rows,use_container_width=True)
    st.dataframe(pairs,use_container_width=True)
    st.caption('Pending counts are directional operation differences, not unique global backlog.')
if 'sync_notice_'+workspace in st.session_state:
    result = dict(st.session_state['sync_notice_'+workspace])
    st.caption('Most recent completed contact in this workspace; not current network settings.')
    st.progress(min(1.0,utilization(result)/100),text=f"Payload utilization: {utilization(result):.1f}%")
    st.write('Last contact:', result['status'])
    for col, (label, value) in zip(st.columns(4), [('Bytes sent', result['bytes_sent']), ('Capacity', result['capacity_bytes']), ('Operations delivered', result['forward']+result['reverse']), ('Pending', result['pending'] if result['pending'] is not None else 'Unknown')]):
        col.metric(label, value)
    ranking = result.pop('ranking', [])
    st.json(result)
    if ranking:
        st.subheader('Scheduling audit — ranked candidates, not delivery receipts')
        st.dataframe(ranking, use_container_width=True)
create, edit, history, semantic, urgency, conflicts = st.tabs(['Create record', 'View / edit records', 'Operation history', 'Semantic duplicates', 'Urgency analysis', 'Semantic conflicts'])
with create:
    with st.form(f'create_{name}', clear_on_submit=True):
        category = st.selectbox('Category', CATEGORIES)
        description = st.text_area('Description')
        location = st.text_input('Location')
        if st.form_submit_button('Save locally'):
            try:
                rid = db.create_record(category, description, location)
                st.session_state['notice'] = f'Record saved on Device {name}: {rid}'
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
    if 'notice' in st.session_state:
        st.success(st.session_state.pop('notice'))
with edit:
    records = db.list_records()
    if not records:
        st.info('No local records yet.')
    else:
        st.dataframe(records, use_container_width=True)
        by_id = {r['record_id']: r for r in records}
        rid = st.selectbox('Record to edit', list(by_id), format_func=lambda x: f"{by_id[x]['description'][:60]} ({x[:8]})", key=f'pick_{name}')
        record = by_id[rid]
        heads = db.heads(rid)
        if len(heads) > 1:
            st.warning('Concurrent versions: review all versions below. Saving changes explicitly resolves this conflict.')
        st.json([{'clock': json.loads(h['clock']), 'record': json.loads(h['payload'])} for h in heads])
        with st.form(f'edit_{name}_{rid}_{record["version"]}'):
            cat = st.selectbox('Category', CATEGORIES, index=CATEGORIES.index(record['category']))
            desc = st.text_area('Description', record['description'])
            loc = st.text_input('Location', record['location'])
            if st.form_submit_button('Save changes'):
                try:
                    db.update_record(rid, cat, desc, loc)
                    st.session_state['notice'] = f'Record updated on Device {name}'
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
with history:
    ops = db.list_operations()
    if ops:
        st.dataframe(ops, use_container_width=True)
    else:
        st.info('No operations logged yet.')

with semantic:
    from semantic_engine import find_duplicates
    st.subheader('Potential semantic duplicates')
    st.caption('Scans current representative records on this device only. No records are modified.')
    threshold = st.slider('Cosine similarity threshold', 0.0, 1.0, 0.8, 0.01)
    if st.button('Scan local records'):
        try:
            with st.spinner('Analyzing records locally...'):
                matches = find_duplicates(db.list_records(), threshold)
            if matches:
                st.warning(f'{len(matches)} candidate pairs require human review.')
                st.dataframe(matches, use_container_width=True)
            else:
                st.info('No candidate pairs at this threshold.')
        except Exception as exc:
            st.error(f'Semantic scan unavailable: {exc}')

with urgency:
    from priority_model import predict_urgency
    st.subheader('AI urgency analysis')
    st.caption('Experimental predictions only; human review required. No records or transfer priorities are changed.')
    if st.button('Classify local records'):
        try:
            rows=db.list_records()
            predictions=predict_urgency([r['description'] for r in rows])
            from collections import Counter
            counts=Counter(p['urgency'] for p in predictions)
            for col,label in zip(st.columns(3),['Critical','Moderate','Routine']):
                col.metric(label,counts[label])
            if counts:
                st.bar_chart(__import__("pandas").DataFrame({"Reports": counts}))
            st.dataframe([dict(record_id=r['record_id'], description=r['description'], urgency=p['urgency'], score=p['urgency_score'], **p['probabilities']) for r,p in zip(rows,predictions)],use_container_width=True)
        except Exception as exc:
            st.error(f'Urgency analysis unavailable: {exc}')

with conflicts:
    from conflict_detector import find_conflicts
    st.subheader('Potential semantic contradictions')
    st.caption('Same category and location; independent record IDs. Reports may refer to different times. Human review required.')
    nli_threshold = st.slider('Contradiction threshold',0.0,1.0,0.8,0.01)
    if st.button('Scan semantic conflicts'):
        try:
            with st.spinner('Running local NLI inference...'):
                matches = find_conflicts(db.list_records(),nli_threshold)
            if matches:
                st.warning(f'{len(matches)} potential contradictions require review.')
                st.dataframe(matches,use_container_width=True)
            else:
                st.info('No candidates at this threshold.')
        except Exception as exc:
            st.error(f'NLI scan unavailable: {exc}')
