"""
HR Workforce Intelligence Dashboard
Built for: Premier Services & Recruitment — Demo by Islam Ashraf
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os, pathlib

# ── PAGE CONFIG ───────────────────────────────────────────────────
st.set_page_config(
    page_title="Premier HR Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── THEME CSS ─────────────────────────────────────────────────────
st.markdown("""
<style>
/* Font & background */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* Sidebar */
[data-testid="stSidebar"] { background: #1B3A5C !important; }
[data-testid="stSidebar"] * { color: #EAF2F8 !important; }
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stMultiSelect label { color: #AED6F1 !important; font-size:12px; }

/* KPI cards */
.kpi-card {
    background: linear-gradient(135deg, #1B3A5C 0%, #2E6090 100%);
    border-radius: 12px; padding: 18px 20px; color: white;
    border-left: 4px solid #2E8B8B;
    box-shadow: 0 4px 15px rgba(27,58,92,0.2);
}
.kpi-value { font-size: 32px; font-weight: 700; color: #AED6F1; line-height:1.1; }
.kpi-label { font-size: 12px; color: #7FB3D3; margin-top:4px; text-transform:uppercase; letter-spacing:0.5px; }
.kpi-delta { font-size: 13px; margin-top:6px; }
.kpi-up   { color: #58D68D; }
.kpi-down { color: #EC7063; }

/* Section headers */
.section-header {
    font-size: 16px; font-weight: 600; color: #1B3A5C;
    border-left: 4px solid #2E8B8B; padding-left: 10px;
    margin: 24px 0 12px 0;
}

/* Top banner */
.top-banner {
    background: linear-gradient(90deg, #1B3A5C 0%, #2E6090 60%, #2E8B8B 100%);
    border-radius: 12px; padding: 20px 28px; margin-bottom: 24px;
    display: flex; align-items: center; justify-content: space-between;
}
.banner-title { color: white; font-size: 22px; font-weight: 700; }
.banner-sub   { color: #AED6F1; font-size: 13px; margin-top: 4px; }
.banner-badge {
    background: rgba(255,255,255,0.15); border-radius: 8px;
    padding: 8px 16px; color: #AED6F1; font-size: 12px; text-align:center;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap: 8px; }
.stTabs [data-baseweb="tab"] {
    background: #EAF2F8; border-radius: 8px 8px 0 0;
    color: #1B3A5C; font-weight: 500; padding: 8px 20px;
}
.stTabs [aria-selected="true"] {
    background: #1B3A5C !important; color: white !important;
}

/* Footer */
.footer {
    text-align: center; color: #888; font-size: 11px;
    margin-top: 40px; padding-top: 16px;
    border-top: 1px solid #EAF2F8;
}
</style>
""", unsafe_allow_html=True)

# ── DATA LOADER ───────────────────────────────────────────────────
BASE = pathlib.Path(__file__).parent

@st.cache_data
def load_data():
    emp  = pd.read_csv(BASE / "data_employees.csv",  parse_dates=["hire_date", "leave_date"])
    pipe = pd.read_csv(BASE / "data_pipeline.csv",   parse_dates=["applied_date"])
    kpis = pd.read_csv(BASE / "data_kpis.csv")
    hc   = pd.read_csv(BASE / "data_headcount.csv")
    return emp, pipe, kpis, hc

emp, pipe, kpis, hc = load_data()

# ── SIDEBAR FILTERS ───────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎛️ Filters")
    st.markdown("---")
    
    all_depts = ["All Departments"] + sorted(emp["department"].unique().tolist())
    sel_dept = st.selectbox("Department", all_depts)
    
    sel_status = st.multiselect(
        "Employee Status",
        ["Active", "Left"],
        default=["Active", "Left"]
    )
    
    sel_gender = st.multiselect(
        "Gender",
        ["Male", "Female"],
        default=["Male", "Female"]
    )
    
    st.markdown("---")
    st.markdown("**Recruitment Pipeline**")
    sel_stage = st.multiselect(
        "Pipeline Stage",
        pipe["stage"].unique().tolist(),
        default=pipe["stage"].unique().tolist()
    )
    
    st.markdown("---")
    st.markdown("""
    <div style='color:#7FB3D3; font-size:11px; line-height:1.6'>
    📊 <b>HR Workforce Intelligence</b><br>
    Built for Premier Services & Recruitment<br><br>
    Data Analyst Demo Project<br>
    <b style='color:#AED6F1'>Islam Ashraf</b>
    </div>
    """, unsafe_allow_html=True)

# ── FILTER DATA ───────────────────────────────────────────────────
femp = emp.copy()
if sel_dept != "All Departments":
    femp = femp[femp["department"] == sel_dept]
femp = femp[femp["status"].isin(sel_status)]
femp = femp[femp["gender"].isin(sel_gender)]
fpipe = pipe[pipe["stage"].isin(sel_stage)]

# ── DERIVED METRICS ───────────────────────────────────────────────
active_emp    = femp[femp["status"] == "Active"]
left_emp      = femp[femp["status"] == "Left"]
total_n       = len(femp)
active_n      = len(active_emp)
turnover_rate = round(len(left_emp) / max(total_n, 1) * 100, 1)
avg_perf      = round(active_emp["performance"].mean(), 2) if len(active_emp) else 0
hired_pipe    = pipe[pipe["stage"] == "Hired"]
avg_tth       = round(hired_pipe["time_to_hire"].mean(), 1) if len(hired_pipe) else 0
fill_rate     = round(len(hired_pipe) / len(pipe) * 100, 1)

# ── TOP BANNER ────────────────────────────────────────────────────
st.markdown(f"""
<div class="top-banner">
  <div>
    <div class="banner-title">📊 HR Workforce Intelligence Dashboard</div>
    <div class="banner-sub">Premier Services & Recruitment — Real-Time Workforce Analytics</div>
  </div>
  <div class="banner-badge">
    🗓️ Last updated: Jan 2025<br>
    👥 {active_n} Active Employees
  </div>
</div>
""", unsafe_allow_html=True)

# ── KPI ROW ───────────────────────────────────────────────────────
k1, k2, k3, k4, k5 = st.columns(5)

with k1:
    st.markdown(f"""
    <div class="kpi-card">
      <div class="kpi-value">{active_n}</div>
      <div class="kpi-label">Active Employees</div>
      <div class="kpi-delta kpi-up">▲ +12 vs last quarter</div>
    </div>""", unsafe_allow_html=True)

with k2:
    color = "kpi-down" if turnover_rate > 20 else "kpi-up"
    arrow = "▼" if turnover_rate > 20 else "▲"
    st.markdown(f"""
    <div class="kpi-card">
      <div class="kpi-value">{turnover_rate}%</div>
      <div class="kpi-label">Turnover Rate</div>
      <div class="kpi-delta {color}">{arrow} Industry avg: 22%</div>
    </div>""", unsafe_allow_html=True)

with k3:
    st.markdown(f"""
    <div class="kpi-card">
      <div class="kpi-value">{avg_tth}d</div>
      <div class="kpi-label">Avg. Time to Hire</div>
      <div class="kpi-delta kpi-up">▼ -3 days vs last month</div>
    </div>""", unsafe_allow_html=True)

with k4:
    st.markdown(f"""
    <div class="kpi-card">
      <div class="kpi-value">{fill_rate}%</div>
      <div class="kpi-label">Pipeline Fill Rate</div>
      <div class="kpi-delta kpi-up">▲ +4% vs last quarter</div>
    </div>""", unsafe_allow_html=True)

with k5:
    st.markdown(f"""
    <div class="kpi-card">
      <div class="kpi-value">{avg_perf}/5</div>
      <div class="kpi-label">Avg. Performance Score</div>
      <div class="kpi-delta kpi-up">▲ +0.2 vs last year</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── TABS ──────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "👥  Workforce Overview",
    "🔄  Recruitment Pipeline",
    "📈  KPI Trends",
    "🏢  Department Analysis"
])

COLORS = ["#1B3A5C","#2E6090","#2E8B8B","#5DADE2","#48C9B0","#85C1E9","#A9CCE3"]

# ════════════════════════════════════════════════════════════════
# TAB 1 — WORKFORCE OVERVIEW
# ════════════════════════════════════════════════════════════════
with tab1:
    c1, c2 = st.columns([1.2, 1])

    with c1:
        st.markdown('<div class="section-header">Headcount by Department</div>', unsafe_allow_html=True)
        dept_counts = femp[femp["status"]=="Active"].groupby("department").size().reset_index(name="count")
        dept_counts = dept_counts.sort_values("count", ascending=True)
        fig = px.bar(dept_counts, x="count", y="department", orientation="h",
                     color="count", color_continuous_scale=["#AED6F1","#1B3A5C"],
                     text="count")
        fig.update_traces(textposition="outside")
        fig.update_layout(
            paper_bgcolor="white", plot_bgcolor="white",
            coloraxis_showscale=False,
            margin=dict(l=10, r=30, t=10, b=10), height=300,
            xaxis_title="", yaxis_title="",
            font=dict(family="Inter", size=12)
        )
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.markdown('<div class="section-header">Gender Distribution</div>', unsafe_allow_html=True)
        gen = femp[femp["status"]=="Active"]["gender"].value_counts().reset_index()
        gen.columns = ["gender","count"]
        fig2 = px.pie(gen, names="gender", values="count",
                      color_discrete_sequence=["#1B3A5C","#2E8B8B"],
                      hole=0.55)
        fig2.update_traces(textposition="outside", textinfo="percent+label")
        fig2.update_layout(paper_bgcolor="white", margin=dict(l=10,r=10,t=10,b=10),
                           height=300, showlegend=False,
                           font=dict(family="Inter", size=12))
        st.plotly_chart(fig2, use_container_width=True)

    # Turnover Reasons + Age Distribution
    c3, c4 = st.columns(2)
    with c3:
        st.markdown('<div class="section-header">Turnover Reasons</div>', unsafe_allow_html=True)
        left_df = femp[femp["status"]=="Left"]["leave_reason"].value_counts().reset_index()
        left_df.columns = ["reason","count"]
        fig3 = px.bar(left_df, x="reason", y="count", color="count",
                      color_continuous_scale=["#AED6F1","#1B3A5C"], text="count")
        fig3.update_traces(textposition="outside")
        fig3.update_layout(paper_bgcolor="white", plot_bgcolor="white",
                           coloraxis_showscale=False, height=280,
                           margin=dict(l=10,r=10,t=10,b=60),
                           xaxis_title="", yaxis_title="Count",
                           font=dict(family="Inter", size=11))
        st.plotly_chart(fig3, use_container_width=True)

    with c4:
        st.markdown('<div class="section-header">Age Distribution (Active)</div>', unsafe_allow_html=True)
        fig4 = px.histogram(active_emp, x="age", nbins=12,
                            color_discrete_sequence=["#2E6090"])
        fig4.update_layout(paper_bgcolor="white", plot_bgcolor="white",
                           height=280, margin=dict(l=10,r=10,t=10,b=40),
                           xaxis_title="Age", yaxis_title="Count",
                           font=dict(family="Inter", size=11),
                           bargap=0.1)
        st.plotly_chart(fig4, use_container_width=True)

    # Performance distribution
    st.markdown('<div class="section-header">Performance Score Distribution</div>', unsafe_allow_html=True)
    bins = pd.cut(active_emp["performance"], bins=[1,2,3,4,5],
                  labels=["1-2  (Needs Improvement)","2-3  (Developing)","3-4  (Meets Expectations)","4-5  (Exceeds Expectations)"])
    perf_df = bins.value_counts().reset_index()
    perf_df.columns = ["Band","Count"]
    fig5 = px.bar(perf_df, x="Band", y="Count",
                  color="Band",
                  color_discrete_sequence=["#EC7063","#F0B27A","#58D68D","#1B3A5C"],
                  text="Count")
    fig5.update_traces(textposition="outside")
    fig5.update_layout(paper_bgcolor="white", plot_bgcolor="white",
                       height=260, showlegend=False,
                       margin=dict(l=10,r=10,t=10,b=10),
                       xaxis_title="", yaxis_title="",
                       font=dict(family="Inter", size=12))
    st.plotly_chart(fig5, use_container_width=True)

# ════════════════════════════════════════════════════════════════
# TAB 2 — RECRUITMENT PIPELINE
# ════════════════════════════════════════════════════════════════
with tab2:
    c1, c2 = st.columns([1.3, 1])

    with c1:
        st.markdown('<div class="section-header">Candidate Pipeline Funnel</div>', unsafe_allow_html=True)
        stage_order = ["Applied","Screened","Interviewed","Offered","Hired"]
        funnel_df = fpipe[fpipe["stage"].isin(stage_order)]["stage"].value_counts()
        funnel_df = funnel_df.reindex(stage_order, fill_value=0).reset_index()
        funnel_df.columns = ["stage","count"]
        fig_f = go.Figure(go.Funnel(
            y=funnel_df["stage"], x=funnel_df["count"],
            textinfo="value+percent initial",
            marker=dict(color=["#1B3A5C","#2E6090","#2E8B8B","#5DADE2","#48C9B0"]),
            connector=dict(line=dict(color="#ccc", width=1))
        ))
        fig_f.update_layout(paper_bgcolor="white", margin=dict(l=10,r=10,t=10,b=10),
                            height=320, font=dict(family="Inter", size=12))
        st.plotly_chart(fig_f, use_container_width=True)

    with c2:
        st.markdown('<div class="section-header">Candidate Source Mix</div>', unsafe_allow_html=True)
        src = fpipe["source"].value_counts().reset_index()
        src.columns = ["source","count"]
        fig_s = px.pie(src, names="source", values="count",
                       color_discrete_sequence=COLORS, hole=0.45)
        fig_s.update_traces(textposition="outside", textinfo="percent+label")
        fig_s.update_layout(paper_bgcolor="white", margin=dict(l=10,r=10,t=10,b=10),
                            height=320, showlegend=False,
                            font=dict(family="Inter", size=12))
        st.plotly_chart(fig_s, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        st.markdown('<div class="section-header">Pipeline by Seniority Level</div>', unsafe_allow_html=True)
        seniority_stage = fpipe.groupby(["seniority","stage"]).size().reset_index(name="count")
        fig_ss = px.bar(seniority_stage, x="seniority", y="count", color="stage",
                        color_discrete_sequence=COLORS,
                        barmode="stack",
                        category_orders={"seniority":["Junior","Mid","Senior","Executive"]})
        fig_ss.update_layout(paper_bgcolor="white", plot_bgcolor="white",
                             height=280, margin=dict(l=10,r=10,t=10,b=10),
                             xaxis_title="", yaxis_title="Candidates",
                             legend=dict(orientation="h", y=-0.25, font=dict(size=10)),
                             font=dict(family="Inter", size=11))
        st.plotly_chart(fig_ss, use_container_width=True)

    with c4:
        st.markdown('<div class="section-header">Top Clients by Hired Candidates</div>', unsafe_allow_html=True)
        top_clients = fpipe[fpipe["stage"]=="Hired"]["client"].value_counts().head(8).reset_index()
        top_clients.columns = ["client","placed"]
        fig_cl = px.bar(top_clients, x="placed", y="client", orientation="h",
                        color="placed", color_continuous_scale=["#AED6F1","#1B3A5C"],
                        text="placed")
        fig_cl.update_traces(textposition="outside")
        fig_cl.update_layout(paper_bgcolor="white", plot_bgcolor="white",
                             coloraxis_showscale=False, height=280,
                             margin=dict(l=10,r=30,t=10,b=10),
                             xaxis_title="", yaxis_title="",
                             font=dict(family="Inter", size=11))
        st.plotly_chart(fig_cl, use_container_width=True)

    # TTH by department
    st.markdown('<div class="section-header">Time-to-Hire Distribution (Hired Candidates)</div>', unsafe_allow_html=True)
    tth_dept = pipe[pipe["stage"]=="Hired"].groupby("target_dept")["time_to_hire"].mean().reset_index()
    tth_dept.columns = ["department","avg_days"]
    tth_dept = tth_dept.sort_values("avg_days", ascending=False)
    tth_dept["avg_days"] = tth_dept["avg_days"].round(1)
    fig_tth = px.bar(tth_dept, x="department", y="avg_days",
                     color="avg_days", color_continuous_scale=["#48C9B0","#EC7063"],
                     text="avg_days")
    fig_tth.update_traces(textposition="outside")
    fig_tth.update_layout(paper_bgcolor="white", plot_bgcolor="white",
                          coloraxis_showscale=False, height=280,
                          margin=dict(l=10,r=10,t=10,b=60),
                          xaxis_title="", yaxis_title="Avg. Days",
                          font=dict(family="Inter", size=11))
    st.plotly_chart(fig_tth, use_container_width=True)

# ════════════════════════════════════════════════════════════════
# TAB 3 — KPI TRENDS
# ════════════════════════════════════════════════════════════════
with tab3:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="section-header">Monthly Hires vs Resignations</div>', unsafe_allow_html=True)
        fig_hr = go.Figure()
        fig_hr.add_trace(go.Scatter(x=kpis["month"], y=kpis["new_hires"],
                                    name="New Hires", mode="lines+markers",
                                    line=dict(color="#2E8B8B", width=2.5),
                                    marker=dict(size=6)))
        fig_hr.add_trace(go.Scatter(x=kpis["month"], y=kpis["resignations"],
                                    name="Resignations", mode="lines+markers",
                                    line=dict(color="#EC7063", width=2.5),
                                    marker=dict(size=6)))
        fig_hr.update_layout(paper_bgcolor="white", plot_bgcolor="#FAFCFE",
                             height=280, margin=dict(l=10,r=10,t=10,b=10),
                             legend=dict(orientation="h", y=-0.2),
                             xaxis=dict(tickangle=-45, tickfont=dict(size=10)),
                             font=dict(family="Inter", size=11))
        st.plotly_chart(fig_hr, use_container_width=True)

    with c2:
        st.markdown('<div class="section-header">Avg. Time-to-Hire Trend (days)</div>', unsafe_allow_html=True)
        fig_tth2 = go.Figure()
        fig_tth2.add_trace(go.Scatter(x=kpis["month"], y=kpis["avg_time_to_hire"],
                                      name="Avg TTH", mode="lines+markers",
                                      fill="tozeroy", fillcolor="rgba(46,139,139,0.1)",
                                      line=dict(color="#1B3A5C", width=2.5),
                                      marker=dict(size=6)))
        fig_tth2.add_hline(y=28, line_dash="dash", line_color="#EC7063",
                           annotation_text="Target: 28d", annotation_position="right")
        fig_tth2.update_layout(paper_bgcolor="white", plot_bgcolor="#FAFCFE",
                               height=280, margin=dict(l=10,r=10,t=10,b=10),
                               xaxis=dict(tickangle=-45, tickfont=dict(size=10)),
                               font=dict(family="Inter", size=11))
        st.plotly_chart(fig_tth2, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        st.markdown('<div class="section-header">Monthly Placement Revenue (EGP)</div>', unsafe_allow_html=True)
        fig_rev = go.Figure()
        fig_rev.add_trace(go.Bar(x=kpis["month"], y=kpis["placements_revenue"],
                                 marker_color="#1B3A5C", name="Revenue"))
        fig_rev.add_trace(go.Scatter(x=kpis["month"],
                                     y=kpis["placements_revenue"].rolling(3).mean(),
                                     mode="lines", name="3-mo Average",
                                     line=dict(color="#2E8B8B", width=2.5, dash="dot")))
        fig_rev.update_layout(paper_bgcolor="white", plot_bgcolor="#FAFCFE",
                              height=280, margin=dict(l=10,r=10,t=10,b=10),
                              legend=dict(orientation="h", y=-0.2),
                              xaxis=dict(tickangle=-45, tickfont=dict(size=10)),
                              yaxis=dict(tickformat=","),
                              font=dict(family="Inter", size=11))
        st.plotly_chart(fig_rev, use_container_width=True)

    with c4:
        st.markdown('<div class="section-header">Client Satisfaction Score Trend</div>', unsafe_allow_html=True)
        fig_cs = go.Figure()
        fig_cs.add_trace(go.Scatter(x=kpis["month"], y=kpis["client_satisfaction"],
                                    name="Satisfaction", mode="lines+markers",
                                    fill="tozeroy", fillcolor="rgba(27,58,92,0.08)",
                                    line=dict(color="#2E6090", width=2.5),
                                    marker=dict(size=6)))
        fig_cs.add_hline(y=4.0, line_dash="dash", line_color="#F0B27A",
                         annotation_text="Min target: 4.0")
        fig_cs.update_layout(paper_bgcolor="white", plot_bgcolor="#FAFCFE",
                             height=280, margin=dict(l=10,r=10,t=10,b=10),
                             yaxis=dict(range=[3.5, 5.0]),
                             xaxis=dict(tickangle=-45, tickfont=dict(size=10)),
                             font=dict(family="Inter", size=11))
        st.plotly_chart(fig_cs, use_container_width=True)

    # Open vs Filled positions
    st.markdown('<div class="section-header">Open Positions vs Filled per Month</div>', unsafe_allow_html=True)
    fig_of = go.Figure()
    fig_of.add_trace(go.Bar(x=kpis["month"], y=kpis["open_positions"],
                            name="Open Positions", marker_color="#AED6F1"))
    fig_of.add_trace(go.Bar(x=kpis["month"], y=kpis["filled_positions"],
                            name="Filled Positions", marker_color="#1B3A5C"))
    fig_of.update_layout(barmode="group", paper_bgcolor="white", plot_bgcolor="#FAFCFE",
                         height=260, margin=dict(l=10,r=10,t=10,b=10),
                         legend=dict(orientation="h", y=-0.2),
                         xaxis=dict(tickangle=-45, tickfont=dict(size=10)),
                         font=dict(family="Inter", size=11))
    st.plotly_chart(fig_of, use_container_width=True)

# ════════════════════════════════════════════════════════════════
# TAB 4 — DEPARTMENT ANALYSIS
# ════════════════════════════════════════════════════════════════
with tab4:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="section-header">Headcount vs Target by Department</div>', unsafe_allow_html=True)
        fig_hc = go.Figure()
        fig_hc.add_trace(go.Bar(name="Actual", x=hc["department"], y=hc["headcount"],
                                marker_color="#1B3A5C"))
        fig_hc.add_trace(go.Bar(name="Target", x=hc["department"], y=hc["target"],
                                marker_color="#2E8B8B", opacity=0.65))
        fig_hc.update_layout(barmode="group", paper_bgcolor="white", plot_bgcolor="#FAFCFE",
                             height=300, margin=dict(l=10,r=10,t=10,b=80),
                             xaxis=dict(tickangle=-30, tickfont=dict(size=10)),
                             legend=dict(orientation="h", y=-0.35),
                             font=dict(family="Inter", size=11))
        st.plotly_chart(fig_hc, use_container_width=True)

    with c2:
        st.markdown('<div class="section-header">Avg. Salary by Department (EGP)</div>', unsafe_allow_html=True)
        sal_dept = active_emp.groupby("department")["salary_egp"].mean().reset_index()
        sal_dept.columns = ["department","avg_salary"]
        sal_dept = sal_dept.sort_values("avg_salary", ascending=True)
        sal_dept["avg_salary"] = sal_dept["avg_salary"].round(0).astype(int)
        fig_sal = px.bar(sal_dept, x="avg_salary", y="department", orientation="h",
                         color="avg_salary", color_continuous_scale=["#AED6F1","#1B3A5C"],
                         text="avg_salary")
        fig_sal.update_traces(texttemplate="%{text:,}", textposition="outside")
        fig_sal.update_layout(paper_bgcolor="white", plot_bgcolor="white",
                              coloraxis_showscale=False, height=300,
                              margin=dict(l=10,r=60,t=10,b=10),
                              xaxis_title="", yaxis_title="",
                              font=dict(family="Inter", size=11))
        st.plotly_chart(fig_sal, use_container_width=True)

    # Avg tenure + performance scatter
    c3, c4 = st.columns(2)
    with c3:
        st.markdown('<div class="section-header">Avg. Tenure by Department (months)</div>', unsafe_allow_html=True)
        tenure_df = hc[["department","avg_tenure_months"]].sort_values("avg_tenure_months")
        fig_ten = px.bar(tenure_df, x="avg_tenure_months", y="department", orientation="h",
                         color="avg_tenure_months", color_continuous_scale=["#AED6F1","#1B3A5C"],
                         text="avg_tenure_months")
        fig_ten.update_traces(textposition="outside")
        fig_ten.update_layout(paper_bgcolor="white", plot_bgcolor="white",
                              coloraxis_showscale=False, height=280,
                              margin=dict(l=10,r=40,t=10,b=10),
                              xaxis_title="Months", yaxis_title="",
                              font=dict(family="Inter", size=11))
        st.plotly_chart(fig_ten, use_container_width=True)

    with c4:
        st.markdown('<div class="section-header">Salary vs Performance (Active Employees)</div>', unsafe_allow_html=True)
        fig_sc = px.scatter(active_emp, x="salary_egp", y="performance",
                            color="department", size_max=8,
                            color_discrete_sequence=COLORS,
                            opacity=0.7)
        fig_sc.update_layout(paper_bgcolor="white", plot_bgcolor="#FAFCFE",
                             height=280, margin=dict(l=10,r=10,t=10,b=10),
                             xaxis_title="Salary (EGP)", yaxis_title="Performance",
                             legend=dict(font=dict(size=9), y=0.5),
                             font=dict(family="Inter", size=11))
        st.plotly_chart(fig_sc, use_container_width=True)

    # Department summary table
    st.markdown('<div class="section-header">Department Summary Table</div>', unsafe_allow_html=True)
    dept_summary = active_emp.groupby("department").agg(
        Headcount=("employee_id","count"),
        Avg_Salary=("salary_egp", lambda x: f"{x.mean():,.0f} EGP"),
        Avg_Performance=("performance", lambda x: f"{x.mean():.2f} / 5"),
        Avg_Age=("age", lambda x: f"{x.mean():.0f} yrs"),
    ).reset_index()
    dept_summary.columns = ["Department","Headcount","Avg Salary","Avg Performance","Avg Age"]
    st.dataframe(dept_summary, use_container_width=True, hide_index=True)

# ── FOOTER ────────────────────────────────────────────────────────
st.markdown("""
<div class="footer">
  Built by <b>Islam Ashraf</b> · Data Analyst · Cairo, Egypt<br>
  Demo project for <b>Premier Services & Recruitment</b> | Data is synthetic and for demonstration purposes only
</div>
""", unsafe_allow_html=True)
