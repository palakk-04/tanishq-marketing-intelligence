import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_absolute_error, mean_squared_error
from pathlib import Path
from io import BytesIO

st.set_page_config(page_title="Tanishq Marketing Intelligence", page_icon="💎", layout="wide")
NAVY, GOLD = "#123B5D", "#B9975B"
st.markdown(f"""
<style>
.block-container {{padding-top:1.8rem}}
h1,h2,h3 {{color:{NAVY}}}
/* High-contrast metric cards: navy background with white text */
div[data-testid="stMetric"] {{
    background:#123B5D !important;
    border:1px solid #B9975B !important;
    padding:14px !important;
    border-radius:10px !important;
}}
div[data-testid="stMetric"] * {{
    color:#FFFFFF !important;
    opacity:1 !important;
}}
div[data-testid="stMetric"] label,
div[data-testid="stMetricLabel"],
div[data-testid="stMetricValue"],
div[data-testid="stMetricDelta"] {{
    color:#FFFFFF !important;
}}
</style>
""", unsafe_allow_html=True)

st.title("TANISHQ")
st.subheader("Marketing Intelligence Dashboard")
st.caption("Search-interest forecasting and AI-powered marketing decision support")

@st.cache_data
def load_data(blob):
    d = pd.read_csv(BytesIO(blob))
    d.columns = [str(c).replace("\ufeff", "").strip() for c in d.columns]
    if not {"Time","Tanishq"}.issubset(d.columns):
        raise ValueError("CSV must contain columns named Time and Tanishq.")
    d["Time"] = pd.to_datetime(d["Time"], errors="coerce", dayfirst=False)
    d["Tanishq"] = pd.to_numeric(d["Tanishq"], errors="coerce")
    d = d.dropna(subset=["Time","Tanishq"]).sort_values("Time")
    return d.set_index("Time").resample("MS").mean().dropna()["Tanishq"]

def smape(a,b):
    den=np.abs(a)+np.abs(b)
    return float(np.mean(np.divide(2*np.abs(a-b),den,out=np.zeros_like(den,dtype=float),where=den!=0))*100)

def fit_hw(s):
    try:
        return ExponentialSmoothing(s,trend="add",seasonal="add",seasonal_periods=12,initialization_method="estimated").fit(optimized=True)
    except Exception:
        return ExponentialSmoothing(s,trend="add",initialization_method="estimated").fit(optimized=True)

with st.sidebar:
    st.header("Data")
    upload=st.file_uploader("Upload refreshed Google Trends CSV",type=["csv"])
    st.caption("Required columns: Time, Tanishq")
    horizon=st.selectbox("Forecast horizon (months)",[3,6,12],index=2)

if upload:
    raw=upload.getvalue()
else:
    p=Path(__file__).parent/"Tanishq_CSV.csv"
    if not p.exists():
        st.warning("Upload your Tanishq CSV from the sidebar to begin.")
        st.stop()
    raw=p.read_bytes()

try:
    s=load_data(raw)
except Exception as e:
    st.error(str(e)); st.stop()

if len(s)<30:
    st.error("At least 30 monthly observations are required."); st.stop()

train,test=s.iloc[:-12],s.iloc[-12:]
preds={}
preds["Naïve"]=np.repeat(train.iloc[-1],len(test))
preds["Seasonal Naïve"]=np.array([train.iloc[-12+i%12] for i in range(len(test))])
preds["Holt-Winters"]=np.asarray(fit_hw(train).forecast(len(test)))
rows=[]
for name,pred in preds.items():
    rows.append({"Model":name,"MAE":mean_absolute_error(test,pred),
                 "RMSE":mean_squared_error(test,pred)**0.5,
                 "sMAPE (%)":smape(test.to_numpy(),np.asarray(pred))})
metrics=pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
best=metrics.iloc[0]["Model"]

if best=="Holt-Winters":
    forecast=np.asarray(fit_hw(s).forecast(horizon))
elif best=="Seasonal Naïve":
    forecast=np.array([s.iloc[-12+i%12] for i in range(horizon)])
else:
    forecast=np.repeat(s.iloc[-1],horizon)

dates=pd.date_range(s.index[-1]+pd.offsets.MonthBegin(1),periods=horizon,freq="MS")
fs=pd.Series(forecast,index=dates)
recent=float(s.tail(3).mean())
nextavg=float(fs.head(3).mean())
change=(nextavg-recent)/recent*100 if recent else 0
best_rmse=float(metrics.loc[metrics.Model==best,"RMSE"].iloc[0])
# Benchmark threshold is configurable; shown explicitly rather than hidden.
benchmark_limit=st.sidebar.number_input("RMSE benchmark threshold",min_value=0.1,value=15.0,step=0.5)
passed=best_rmse<=benchmark_limit
trigger=("HUMAN_REVIEW_LOW_RELIABILITY" if not passed else
         "MARKETING_OPPORTUNITY" if change>=15 else
         "MARKETING_CAUTION" if change<=-15 else "NORMAL")

a,b,c,d=st.columns(4)
a.metric("Recent 3-month average",f"{recent:.2f}")
b.metric("Next 3-month forecast average",f"{nextavg:.2f}")
c.metric("Forecast change",f"{change:+.2f}%")
d.metric("Selected model",best)
st.markdown(f"**Current trigger status:** `{trigger}`")
st.caption(f"Data period: {s.index.min():%b %Y} – {s.index.max():%b %Y} · {len(s)} monthly observations")
st.info("Google Trends is a relative, normalised search-interest index. It is not absolute search volume, sales or revenue.")

t1,t2,t3,t4,t5=st.tabs(["Executive Overview","Historical Trends","12-Month Forecast","Model Performance","Marketing Intelligence"])
with t1:
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=s.index,y=s.values,name="Historical",line=dict(color=NAVY,width=2.5)))
    fig.add_trace(go.Scatter(x=fs.index,y=fs.values,name="Forecast",mode="lines+markers",line=dict(color=GOLD,width=3,dash="dash")))
    fig.add_vline(x=s.index[-1],line_dash="dot",line_color="gray")
    fig.update_layout(template="plotly_white",height=430,yaxis_title="Google Trends index")
    st.plotly_chart(fig,use_container_width=True)
with t2:
    st.subheader("Historical monthly search interest")
    st.line_chart(s)
    st.dataframe(s.tail(24).rename("Tanishq search interest").reset_index(),use_container_width=True,hide_index=True)
with t3:
    st.subheader(f"{horizon}-month forecast")
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=s.index,y=s.values,name="Historical",line=dict(color=NAVY,width=2)))
    fig.add_trace(go.Scatter(x=fs.index,y=fs.values,name="Forecast",mode="lines+markers",line=dict(color=GOLD,width=3,dash="dash")))
    fig.update_layout(template="plotly_white",height=430,yaxis_title="Google Trends index")
    st.plotly_chart(fig,use_container_width=True)
    ft=pd.DataFrame({"Month":fs.index.strftime("%B %Y"),"Forecast":fs.round(2).values})
    st.dataframe(ft,use_container_width=True,hide_index=True)
    st.download_button("Download forecast CSV",ft.to_csv(index=False),"tanishq_forecast.csv","text/csv")
with t4:
    st.subheader("Model comparison (last 12 months holdout)")
    st.dataframe(metrics.round(3),use_container_width=True,hide_index=True)
    fig=go.Figure()
    for col in ["MAE","RMSE","sMAPE (%)"]:
        fig.add_trace(go.Bar(name=col,x=metrics.Model,y=metrics[col]))
    fig.update_layout(barmode="group",template="plotly_white",height=400)
    st.plotly_chart(fig,use_container_width=True)
    st.caption(f"Benchmark: RMSE ≤ {benchmark_limit:.2f}. Selected model: {best}.")
with t5:
    st.subheader("Marketing intelligence")
    st.markdown(f"### {trigger.replace('_',' ')}")
    if trigger=="MARKETING_OPPORTUNITY":
        interpretation="Forecast indicates a material increase in relative Tanishq search interest."
        actions=["Validate the increase across relevant product and category searches.","Review campaign visibility and landing-page readiness.","Test relevant creative and audience segments before scaling."]
    elif trigger=="MARKETING_CAUTION":
        interpretation="Forecast indicates a material decline in relative Tanishq search interest."
        actions=["Review search visibility and branded search performance.","Test refreshed creatives and audience engagement approaches.","Monitor category and competitor search patterns."]
    elif trigger=="HUMAN_REVIEW_LOW_RELIABILITY":
        interpretation="Forecast did not meet the selected model reliability benchmark."
        actions=["Review model performance and forecast assumptions.","Check data quality and unusual observations.","Require analyst approval before marketing action."]
    else:
        interpretation="No material increase or decline crossed the predefined trigger thresholds."
        actions=["Continue routine search-interest monitoring.","Review the next monthly data refresh.","Avoid changing campaign plans based on this signal alone."]
    st.write(interpretation)
    st.markdown("**Recommended actions**")
    for x in actions: st.markdown(f"- {x}")
    st.write("**Model reliability:**","Benchmark passed." if passed else "Human review required.")
    st.caption("These are transparent rule-based dashboard suggestions, not live output from the Make.com AI Agent. Google Sheets/Make.com integration can be added as a next step.")

st.divider()
st.caption("Tanishq Marketing Intelligence · Academic project prototype")
