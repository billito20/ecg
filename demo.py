"""Local held-out ECG dataset replay. Run with Streamlit from the project root."""
import json
import time
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from ecg.core import ROOT, CLASSES
from ecg.evaluate import replay_record
from ecg.models import Predictor

st.set_page_config(page_title='ECG Research Replay',layout='wide')
st.title('ECG research replay')
st.caption('REPLAYED MIT-BIH DATASET ECG · MLII · 360 Hz · academic prototype')
st.info('Beat classification is a research task. This system does not diagnose atrial fibrillation or every arrhythmia. Scores are uncalibrated.')

@st.cache_resource
def predictor():
    return Predictor()

@st.cache_data(max_entries=3)
def load_record(record):
    return replay_record(record,predictor())

try:
    manifest=json.loads((ROOT/'artifacts/split_manifest.json').read_text())
    records=manifest['records']['test']
    record=st.sidebar.selectbox('Held-out record',records)
    signal_type=st.sidebar.selectbox('Signal type',['ECG','PPG (unsupported)'])
    if signal_type!='ECG':
        st.error('PPG input rejected. This model was trained only on ECG. Separate PPG training and validation are required.')
        st.stop()
    speed=st.sidebar.select_slider('Replay speed',options=[1,2,5,10],value=1)
    show_raw=st.sidebar.checkbox('Display raw waveform',value=False)
    with st.spinner('Preparing causal filtering, detected peaks, and model inference…'):
        data=load_record(record)
except Exception as exc:
    st.error(f'Inference unavailable: {type(exc).__name__}: {exc}')
    st.stop()

if st.session_state.get('record')!=record:
    st.session_state.update(record=record,cursor=10.0,playing=False,last_tick=time.monotonic())

a,b,c=st.columns([1,1,4])
with a:
    if st.button('Resume',use_container_width=True):
        st.session_state.playing=True; st.session_state.last_tick=time.monotonic()
with b:
    if st.button('Pause',use_container_width=True):
        st.session_state.playing=False
with c:
    position=st.slider('Jump to time (seconds)',2,int(len(data['raw'])/360)-1,10,key=f'jump_{record}')
    if st.session_state.get('jump_value')!=(record,position):
        st.session_state.cursor=float(position)
        st.session_state.jump_value=(record,position)
        st.session_state.last_tick=time.monotonic()

st.caption(f'Selected model: {predictor().kind}. Predictions use detected peaks, an 80 ms confirmation delay and a 350 ms right window. Causal replay is precomputed, then revealed only when its inputs are available.')

@st.fragment(run_every=.5)
def replay_panel():
    now=time.monotonic()
    if st.session_state.playing:
        st.session_state.cursor=min(st.session_state.cursor+(now-st.session_state.last_tick)*speed,len(data['raw'])/360)
    st.session_state.last_tick=now
    cursor=st.session_state.cursor
    end=min(int(cursor*360),len(data['raw']))
    start=max(0,end-10*360)
    visible=(data['available']<end)
    indices=np.flatnonzero(visible)
    recent=indices[data['peaks'][indices]>=start]
    y=data['raw'] if show_raw else data['filtered']
    fig=go.Figure(go.Scatter(x=np.arange(start,end)/360,y=y[start:end],mode='lines',line=dict(color='#246b80',width=1),name='Raw ECG' if show_raw else 'Causally filtered ECG'))
    colors=['#307e62','#b07816','#ca4b4b','#8056ac','#66717d']
    for k,label in enumerate(CLASSES):
        chosen=recent[data['scores'][recent].argmax(1)==k] if len(recent) else []
        peaks=data['peaks'][chosen]
        fig.add_trace(go.Scatter(x=peaks/360,y=y[peaks],mode='markers+text',text=[label]*len(peaks),textposition='top center',
            marker=dict(color=colors[k],size=8),name=label))
    fig.update_layout(height=390,xaxis_title='Record time (s)',yaxis_title='ECG (mV)',margin=dict(l=15,r=15,t=20,b=20),uirevision=record)
    st.plotly_chart(fig,use_container_width=True,key='waveform')
    left,middle,right=st.columns(3)
    left.metric('Replay time',f'{cursor:.1f} s')
    fresh=bool(len(indices) and end-data['peaks'][indices[-1]]<3*360)
    last=indices[-9:]
    bpm=60/np.median(np.diff(data['peaks'][last])/360) if len(last)>=3 and fresh else None
    middle.metric('Estimated BPM (detected peaks)',f'{bpm:.0f}' if bpm is not None else 'Unavailable')
    right.metric('Latest predicted beat',CLASSES[data['scores'][indices[-1]].argmax()] if fresh else 'Unavailable')
    st.subheader('Rule-based rate alert')
    if bpm is None:
        st.write('Insufficient recent detected beats for a rate rule.')
    elif bpm<50 or bpm>120:
        st.warning(f'Demo rate rule triggered: estimated BPM outside 50–120 ({bpm:.0f}). This is separate from the ML output.')
    else:
        st.write('No rate-rule trigger (demo limits 50–120 BPM).')
    st.subheader('Detected-beat model scores')
    rows=[]
    for i in indices[-10:][::-1]:
        scores=data['scores'][i]
        rows.append({'Time (s)':round(data['peaks'][i]/360,3),'Predicted':CLASSES[scores.argmax()],
                     **{f'{label} score':float(scores[k]) for k,label in enumerate(CLASSES)}})
    if rows:
        st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
    else:
        st.write('No completed beat window yet; no prediction is substituted.')

replay_panel()
