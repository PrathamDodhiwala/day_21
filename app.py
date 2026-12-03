"""CIPHER — Network Threat Intelligence Lab. Synthetic data for education."""
from __future__ import annotations
import io
import json
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="CIPHER | Network Intelligence", page_icon="◈", layout="wide", initial_sidebar_state="expanded")
BG="#080F14"; PANEL="#111D24"; BORDER="#25353D"; TEXT="#EDF7F4"; MUTED="#91A8AD"; GREEN="#44F1BC"; AMBER="#FFBE70"; RED="#FF7382"; BLUE="#79AFFF"
CSS="""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');
html,body,[class*="css"],.stApp{font-family:'DM Sans',sans-serif;color:#EDF7F4!important}
.stApp{background:radial-gradient(ellipse at 85% 0%,#102529 0%,#080F14 44%)}
.block-container{max-width:1520px;padding:2.2rem 2.8rem 4rem}
[data-testid="stSidebar"]{background:#0D171D!important;border-right:1px solid #25353D}
[data-testid="stSidebar"]>div:first-child{padding-top:1.2rem}
[data-testid="stSidebar"] *{color:#EAF6F3!important}
[data-testid="stSidebar"] [data-testid="stRadio"] label{background:transparent;border:1px solid transparent;border-radius:10px;padding:8px 10px!important;margin:3px 0}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked){background:#17332F!important;border-color:#2E6657!important}
[data-testid="stSidebar"] [data-testid="stRadio"] label p{font-size:0.93rem!important;font-weight:600}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"]{gap:3px}
[data-testid="stSidebar"] [data-testid="stRadio"] label [data-testid="stMarkdownContainer"]{padding-left:2px}
[data-testid="stSidebar"] [data-testid="stRadio"] label>div:first-child{display:none}
[data-testid="stMetric"]{background:#111D24;border:1px solid #25353D;border-radius:13px;padding:16px 20px}
[data-testid="stMetricLabel"]{color:#91A8AD!important}
[data-testid="stMetricValue"]{color:#EDF7F4!important;font-family:'Space Grotesk',sans-serif}
[data-testid="stMetricDelta"]{font-size:.85rem}
.stButton>button,.stDownloadButton>button{border:1px solid #346A5B!important;background:#17382F!important;color:#EAFBF4!important;border-radius:9px!important;font-weight:700!important}
.stButton>button:hover,.stDownloadButton>button:hover{border-color:#44F1BC!important;background:#205044!important}
[data-testid="stFileUploader"]{background:#101C22;border:1px dashed #386058;border-radius:12px;padding:12px}
[data-testid="stSelectbox"] [data-baseweb="select"], [data-testid="stNumberInput"] input,[data-testid="stTextInput"] input{background:#14232B!important;color:#EDF7F4!important}
[data-baseweb="popover"] *,[role="listbox"] *{color:#EDF7F4!important}
[data-testid="stAlert"]{border-radius:10px}
hr{border-color:#25353D!important}
.hdr{display:flex;align-items:center;justify-content:space-between;border-bottom:1px solid #25353D;padding-bottom:20px;margin-bottom:24px;gap:18px}
.kicker{color:#44F1BC;font-size:11px;letter-spacing:2.5px;font-weight:700;margin-bottom:9px}
.title{font-family:'Space Grotesk',sans-serif;font-size:35px;font-weight:700;line-height:1.1;letter-spacing:-1.2px}
.sub{color:#91A8AD;font-size:14px;margin-top:10px}
.pill{display:inline-block;border:1px solid #2D6A57;background:#13342C;color:#78FFD1;padding:8px 13px;border-radius:99px;font-size:11px;font-weight:800;letter-spacing:1px;white-space:nowrap}
.panelhead{display:flex;align-items:center;justify-content:space-between;margin:8px 0 12px}
.paneltitle{font-family:'Space Grotesk',sans-serif;font-size:17px;font-weight:700}
.panelhint{color:#91A8AD;font-size:12px}
.brand{padding:14px 8px 20px;border-bottom:1px solid #25353D;margin-bottom:20px}
.brandname{font-family:'Space Grotesk',sans-serif;font-size:28px;font-weight:700;letter-spacing:3px;color:#F1FFFB}
.brandname span{color:#44F1BC}
.branddesc{font-size:10px;letter-spacing:2px;color:#91A8AD!important;margin-top:5px}
.status{background:#10251F;border:1px solid #2A5346;border-radius:12px;padding:14px;margin:18px 0;font-size:12px;line-height:1.8}
.signal{display:inline-block;width:7px;height:7px;border-radius:50%;background:#44F1BC;margin-right:7px;box-shadow:0 0 12px #44F1BC}
.banner{background:linear-gradient(110deg,#132D2C,#10202A);border:1px solid #2C4D48;border-radius:14px;padding:20px 24px;margin:6px 0 22px}
.banner h3{margin:0 0 5px;font-family:'Space Grotesk',sans-serif;color:#EFFFF9;font-size:19px}
.banner p{margin:0;color:#A6C6C2;font-size:13px}
.note{border-left:3px solid #FFBE70;background:#201E1B;padding:13px 17px;border-radius:0 9px 9px 0;color:#F5DBB8;font-size:13px}
footer{display:none}
</style>
"""
st.markdown(CSS,unsafe_allow_html=True)

FEATURES=["duration_ms","bytes_sent","bytes_received","packets","dest_port","failed_attempts"]
@st.cache_data(show_spinner=False)
def make_demo(seed:int=21,n:int=2200):
    rng=np.random.default_rng(seed)
    start=datetime(2026,11,18,8,0)
    t=np.sort(rng.uniform(0,24*60,n))
    services=np.array(["web-gateway","auth-service","database","api-edge","dns-resolver","file-transfer"])
    service=rng.choice(services,n,p=[.28,.21,.14,.21,.09,.07])
    anomalous=rng.random(n)<.075
    dur=np.clip(rng.lognormal(5.1,.75,n),5,9000)
    sent=np.clip(rng.lognormal(8.0,1.0,n),30,2_000_000)
    received=np.clip(rng.lognormal(8.7,.95,n),20,3_000_000)
    packets=np.clip((sent+received)/rng.uniform(300,1100,n),1,15000)
    failed=rng.poisson(.18,n)
    dur[anomalous]*=rng.uniform(3,10,anomalous.sum())
    sent[anomalous]*=rng.uniform(5,30,anomalous.sum())
    packets[anomalous]*=rng.uniform(2,8,anomalous.sum())
    failed[anomalous]+=rng.integers(2,15,anomalous.sum())
    ports=rng.choice([80,443,53,22,3306,8080,3389],n,p=[.16,.47,.10,.08,.08,.08,.03])
    ips=[f"10.{rng.integers(0,5)}.{rng.integers(0,255)}.{rng.integers(1,255)}" for _ in range(n)]
    dst=[f"172.16.{rng.integers(0,20)}.{rng.integers(1,255)}" for _ in range(n)]
    return pd.DataFrame({"timestamp":[start+timedelta(minutes=float(v)) for v in t],"source_ip":ips,"destination_ip":dst,"service":service,"protocol":rng.choice(["TCP","UDP"],n,p=[.87,.13]),"duration_ms":np.round(dur,1),"bytes_sent":np.round(sent).astype(int),"bytes_received":np.round(received).astype(int),"packets":np.round(packets).astype(int),"dest_port":ports,"failed_attempts":failed})

def clean_upload(file):
    frame=pd.read_csv(file)
    missing=[x for x in FEATURES if x not in frame.columns]
    if missing: raise ValueError("Missing required numeric columns: "+", ".join(missing))
    for col in FEATURES: frame[col]=pd.to_numeric(frame[col],errors="coerce")
    frame=frame.replace([np.inf,-np.inf],np.nan).dropna(subset=FEATURES)
    if len(frame)<30: raise ValueError("At least 30 valid records are required.")
    if "timestamp" not in frame: frame["timestamp"]=pd.date_range("2026-11-18",periods=len(frame),freq="min")
    frame["timestamp"]=pd.to_datetime(frame["timestamp"],errors="coerce")
    frame=frame.dropna(subset=["timestamp"]).copy()
    if len(frame)<30: raise ValueError("At least 30 records with valid timestamps are required.")
    for c in ["source_ip","destination_ip","service","protocol"]:
        if c not in frame: frame[c]="unknown"
        frame[c]=frame[c].fillna("unknown").astype(str)
    return frame

@st.cache_data(show_spinner=False)
def score(df:pd.DataFrame,contamination:float):
    x=df[FEATURES].copy()
    x[FEATURES]=x[FEATURES].clip(lower=0)
    for col in ["duration_ms","bytes_sent","bytes_received","packets"]: x[col]=np.log1p(x[col])
    scaled=StandardScaler().fit_transform(x)
    clf=IsolationForest(n_estimators=140,contamination=contamination,random_state=42,n_jobs=-1)
    clf.fit(scaled)
    out=df.copy()
    out["anomaly_score"]=np.round(-clf.decision_function(scaled),5)
    out["flagged"]=clf.predict(scaled)==-1
    out["risk_band"]=np.where(out["flagged"],"Review","Normal")
    return out

def layout(fig,height=330):
    fig.update_layout(template="plotly_dark",paper_bgcolor=PANEL,plot_bgcolor=PANEL,font=dict(color=TEXT,family="DM Sans"),margin=dict(l=24,r=20,t=20,b=25),height=height,legend=dict(orientation="h",y=1.12,x=0),hovermode="x unified")
    fig.update_xaxes(showgrid=False,zeroline=False,linecolor=BORDER,tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor="#26353C",zeroline=False,tickfont=dict(color=MUTED))
    return fig

def panel(title,hint=""):
    st.markdown(f'<div class="panelhead"><div class="paneltitle">{title}</div><div class="panelhint">{hint}</div></div>',unsafe_allow_html=True)

def header(kicker,title,subtitle):
    st.markdown(f'<div class="hdr"><div><div class="kicker">{kicker}</div><div class="title">{title}</div><div class="sub">{subtitle}</div></div><div class="pill">● SYNTHETIC / LOCAL ANALYSIS</div></div>',unsafe_allow_html=True)

with st.sidebar:
    st.markdown('<div class="brand"><div class="brandname">C<span>◈</span>PHER</div><div class="branddesc">NETWORK INTELLIGENCE / 021</div></div>',unsafe_allow_html=True)
    page=st.radio("WORKSPACES",["01  Command Center","02  Traffic Explorer","03  Threat Investigation","04  Data & Export"],label_visibility="collapsed")
    st.markdown('<div class="status"><span class="signal"></span><b>ANALYSIS ENGINE ONLINE</b><br><span style="color:#91A8AD">Isolation Forest · Local inference</span></div>',unsafe_allow_html=True)
    st.caption("ANALYSIS SETTINGS")
    contamination=st.slider("Expected anomaly fraction",.01,.20,.07,.01,help="Controls the approximate fraction of rows flagged by Isolation Forest.")
    seed=st.number_input("Synthetic data seed",min_value=1,max_value=9999,value=21,step=1)
    st.markdown('<div style="border-top:1px solid #25353D;padding-top:18px;margin-top:20px;font-size:11px;color:#91A8AD">DAY 21 / 60<br>DEFENSIVE SECURITY ANALYTICS</div>',unsafe_allow_html=True)

if "upload_df" not in st.session_state: st.session_state.upload_df=None
raw=st.session_state.upload_df if st.session_state.upload_df is not None else make_demo(int(seed))
result=score(raw,contamination)
flag=result[result.flagged]
flag_pct=100*len(flag)/len(result)
service_summary=result.groupby("service",as_index=False).agg(flows=("flagged","size"),flagged=("flagged","sum"),mean_score=("anomaly_score","mean"))
service_summary["flag_rate"]=100*service_summary.flagged/service_summary.flows
result["minute"]=result.timestamp.dt.floor("30min")
timeline=result.groupby("minute",as_index=False).agg(flows=("flagged","size"),flagged=("flagged","sum"))

if page.startswith("01"):
    header("LIVE TELEMETRY / COMMAND CENTER","Network threat overview","Inspect unusual connection patterns across simulated service traffic.")
    a,b,c,d=st.columns(4)
    a.metric("NETWORK FLOWS",f"{len(result):,}")
    b.metric("FLAGGED CONNECTIONS",f"{len(flag):,}")
    c.metric("ANOMALY RATE",f"{flag_pct:.1f}%")
    d.metric("MONITORED SERVICES",f"{result.service.nunique():,}")
    st.markdown('<div class="banner"><h3>◈ Threat intelligence briefing</h3><p>Outlier scores indicate traffic worth investigating. They do not identify or confirm malicious activity.</p></div>',unsafe_allow_html=True)
    left,right=st.columns([1.65,1],gap="large")
    with left:
        panel("Traffic pulse","30-minute windows")
        fig=go.Figure()
        fig.add_trace(go.Scatter(x=timeline.minute,y=timeline.flows,mode="lines",line=dict(color=GREEN,width=3),fill="tozeroy",fillcolor="rgba(68,241,188,.09)",name="Total flows"))
        fig.add_trace(go.Scatter(x=timeline.minute,y=timeline.flagged,mode="lines",line=dict(color=RED,width=2),name="Flagged"))
        st.plotly_chart(layout(fig,350),use_container_width=True,config={"displayModeBar":False})
    with right:
        panel("Service exposure","Flagged connection rate")
        s=service_summary.sort_values("flag_rate")
        fig=go.Figure(go.Bar(x=s.flag_rate,y=s.service,orientation="h",marker=dict(color=[RED if v>10 else GREEN for v in s.flag_rate]),text=[f"{v:.1f}%" for v in s.flag_rate],textposition="outside"))
        fig.update_xaxes(range=[0,max(12,float(s.flag_rate.max())*1.27)],title="Flagged %")
        st.plotly_chart(layout(fig,350),use_container_width=True,config={"displayModeBar":False})
    panel("Priority investigation queue","Top 8 anomaly scores")
    cols=["timestamp","source_ip","destination_ip","service","dest_port","failed_attempts","anomaly_score"]
    st.dataframe(flag.sort_values("anomaly_score",ascending=False)[cols].head(8),use_container_width=True,hide_index=True)

elif page.startswith("02"):
    header("FLOW ANALYTICS / TRAFFIC EXPLORER","Traffic intelligence","Understand volume, latency, protocols, and endpoint behaviour.")
    c1,c2,c3=st.columns([1,1,1])
    service=c1.selectbox("Service",["All services"]+sorted(result.service.unique().tolist()))
    proto=c2.selectbox("Protocol",["All protocols"]+sorted(result.protocol.unique().tolist()))
    only_flagged=c3.toggle("Flagged traffic only",False)
    filtered=result.copy()
    if service!="All services": filtered=filtered[filtered.service==service]
    if proto!="All protocols": filtered=filtered[filtered.protocol==proto]
    if only_flagged: filtered=filtered[filtered.flagged]
    if filtered.empty: st.warning("No flows match these filters.")
    else:
        x,y,z=st.columns(3)
        x.metric("VISIBLE FLOWS",f"{len(filtered):,}")
        y.metric("MEDIAN DURATION",f"{filtered.duration_ms.median():,.0f} ms")
        z.metric("DATA SENT",f"{filtered.bytes_sent.sum()/1_000_000:,.2f} MB")
        a,b=st.columns([1.45,1],gap="large")
        with a:
            panel("Duration vs outbound volume","Colour indicates anomaly classification")
            fig=go.Figure()
            for label,color,subset in [("Normal",GREEN,filtered[~filtered.flagged]),("Review",RED,filtered[filtered.flagged])]:
                fig.add_trace(go.Scattergl(x=subset.duration_ms,y=subset.bytes_sent,mode="markers",name=label,marker=dict(color=color,size=6,opacity=.55)))
            fig.update_xaxes(type="log",title="Connection duration (ms)")
            fig.update_yaxes(type="log",title="Outbound bytes")
            st.plotly_chart(layout(fig,370),use_container_width=True)
        with b:
            panel("Destination ports","Top 10 by volume")
            p=filtered.dest_port.value_counts().head(10)
            fig=go.Figure(go.Bar(x=p.index.astype(str),y=p.values,marker_color=BLUE))
            fig.update_xaxes(title="Port")
            st.plotly_chart(layout(fig,370),use_container_width=True)
        panel("Connection records",f"{len(filtered):,} rows")
        st.dataframe(filtered.drop(columns="minute").head(500),use_container_width=True,hide_index=True)

elif page.startswith("03"):
    header("ANOMALY REVIEW / INVESTIGATION","Threat investigation","Prioritise statistical outliers and inspect the features behind each alert.")
    st.markdown('<div class="note">⚠ Isolation Forest is unsupervised. Flagged flows are investigation candidates, not confirmed intrusions.</div>',unsafe_allow_html=True)
    st.write("")
    a,b,c=st.columns(3)
    a.metric("QUEUED FOR REVIEW",len(flag))
    b.metric("FLAGGED SOURCES",flag.source_ip.nunique())
    c.metric("MAX ANOMALY SCORE",f"{result.anomaly_score.max():.3f}")
    left,right=st.columns([1.3,1],gap="large")
    with left:
        panel("Highest-risk connections","Descending anomaly score")
        queue=flag.sort_values("anomaly_score",ascending=False).head(100).reset_index(drop=True)
        st.dataframe(queue[["timestamp","source_ip","service","anomaly_score","failed_attempts"]],use_container_width=True,hide_index=True,height=350)
    with right:
        panel("Investigate one connection","Feature-level context")
        if len(queue):
            idx=st.selectbox("Select alert",list(range(len(queue))),format_func=lambda i:f"#{i+1} · {queue.iloc[i]['source_ip']} · {queue.iloc[i]['anomaly_score']:.3f}")
            item=queue.iloc[idx]
            st.markdown(f"**Source:** `{item.source_ip}`  ")
            st.markdown(f"**Destination:** `{item.destination_ip}`  ")
            st.markdown(f"**Service:** `{item.service}` · **Port:** `{item.dest_port}`")
            comp=pd.DataFrame({"feature":FEATURES,"observed":[item[x] for x in FEATURES],"dataset_median":[result[x].median() for x in FEATURES]})
            comp["ratio_to_median"]=comp.observed/comp.dataset_median.replace(0,np.nan)
            st.dataframe(comp,use_container_width=True,hide_index=True)
        else: st.info("No alerts at the selected sensitivity.")
    panel("Anomaly score distribution","Higher values indicate greater outlierness")
    fig=go.Figure()
    for name,color,subset in [("Normal",GREEN,result[~result.flagged]),("Review",RED,flag)]:
        fig.add_trace(go.Histogram(x=subset.anomaly_score,name=name,marker_color=color,opacity=.75,nbinsx=45))
    fig.update_layout(barmode="overlay")
    st.plotly_chart(layout(fig,300),use_container_width=True)

else:
    header("DATA OPERATIONS / EXPORT","Data & reporting","Import flow records, validate fields, and export investigation results.")
    st.markdown('<div class="banner"><h3>Bring your own telemetry</h3><p>Use the sample dataset or upload a CSV with the six required numeric flow features.</p></div>',unsafe_allow_html=True)
    upload=st.file_uploader("Upload network flow CSV",type=["csv"])
    if upload is not None:
        try:
            imported=clean_upload(upload)
            st.success(f"Validated {len(imported):,} records. Click Activate to use this dataset across all workspaces.")
            if st.button("Activate uploaded dataset",type="primary"):
                st.session_state.upload_df=imported
                st.rerun()
        except Exception as exc: st.error(str(exc))
    if st.session_state.upload_df is not None:
        st.info("A custom dataset is currently active.")
        if st.button("Restore synthetic demo"):
            st.session_state.upload_df=None
            st.rerun()
    panel("Required schema","All values must be numeric and non-negative")
    st.code(", ".join(FEATURES),language="text")
    st.caption("Optional columns: timestamp, source_ip, destination_ip, service, protocol. Unknown values are filled with placeholders. The model is fitted to the current dataset; its scores are relative to that dataset.")
    panel("Export centre","Download the currently active analysis")
    a,b,c=st.columns(3)
    a.download_button("↓ Download scored flows",result.drop(columns="minute").to_csv(index=False).encode(),"cipher_scored_flows.csv","text/csv",use_container_width=True)
    b.download_button("↓ Download alert queue",flag.drop(columns="minute").to_csv(index=False).encode(),"cipher_alert_queue.csv","text/csv",use_container_width=True)
    report={"project":"CIPHER","data_source":"uploaded" if st.session_state.upload_df is not None else "synthetic","records":len(result),"flagged":len(flag),"anomaly_fraction":contamination,"features":FEATURES,"method":"Isolation Forest fitted on current dataset; unsupervised anomaly detection"}
    c.download_button("↓ Download JSON summary",json.dumps(report,indent=2).encode(),"cipher_summary.json","application/json",use_container_width=True)
    with st.expander("Preview active dataset"):
        st.dataframe(result.head(50),use_container_width=True,hide_index=True)

st.markdown('<div style="border-top:1px solid #25353D;margin-top:28px;padding-top:14px;color:#789298;font-size:11px;letter-spacing:1px">CIPHER / DAY 21 OF 60 &nbsp; · &nbsp; DEFENSIVE ANALYTICS &nbsp; · &nbsp; DEMONSTRATION ENVIRONMENT</div>',unsafe_allow_html=True)
