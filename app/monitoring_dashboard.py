"""
ML Observability Dashboard - Mortgage Lending Prediction Model

This Streamlit dashboard provides monitoring capabilities for the mortgage
lending ML model using Snowflake ML Observability (MODEL MONITOR).

Features:
- Performance metrics overview (AUC, Accuracy, Precision, Recall)
- Drift detection visualization (PSI, KL Divergence)
- Prediction volume and distribution trends
- Fairness monitoring by county segments
- Alert management

Run with: streamlit run app/monitoring_dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Snowflake connection
from snowflake.snowpark import Session
from snowflake.snowpark.context import get_active_session

# Page configuration
st.set_page_config(
    page_title="ML Observability Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------------------------------------------------------
# Session Management
# -----------------------------------------------------------------------------

@st.cache_resource
def get_session():
    """Get or create Snowflake session."""
    try:
        # Try to get active session (when running in Snowflake)
        return get_active_session()
    except Exception:
        # Create new session (when running locally)
        import os
        connection_params = {
            "account": os.environ.get("SNOWFLAKE_ACCOUNT", ""),
            "user": os.environ.get("SNOWFLAKE_USER", ""),
            "password": os.environ.get("SNOWFLAKE_PASSWORD", ""),
            "role": "ACCOUNTADMIN",
            "warehouse": "COCO_ML_WH_S",
            "database": "COCO_MORTGAGE_LENDING_ML",
            "schema": "MODELS"
        }
        return Session.builder.configs(connection_params).create()

# -----------------------------------------------------------------------------
# Data Fetching Functions
# -----------------------------------------------------------------------------

@st.cache_data(ttl=300)  # Cache for 5 minutes
def get_performance_metrics(_session, metric_name: str, days: int = 30) -> pd.DataFrame:
    """Fetch performance metrics from MODEL MONITOR."""
    try:
        sql = f"""
        SELECT * 
        FROM TABLE(MODEL_MONITOR_PERFORMANCE_METRIC(
            'COCO_MORTGAGE_LENDING_ML.MODELS.MORTGAGE_MODEL_MONITOR',
            '{metric_name}',
            'DAY',
            DATEADD('day', -{days}, CURRENT_TIMESTAMP())::TIMESTAMP_NTZ,
            CURRENT_TIMESTAMP()::TIMESTAMP_NTZ
        ))
        ORDER BY TIMESTAMP_START
        """
        return _session.sql(sql).to_pandas()
    except Exception as e:
        st.warning(f"Could not fetch {metric_name}: {str(e)[:100]}")
        return pd.DataFrame()

@st.cache_data(ttl=300)
def get_drift_metrics(_session, feature: str, days: int = 30) -> pd.DataFrame:
    """Fetch drift metrics (PSI) from MODEL MONITOR."""
    try:
        sql = f"""
        SELECT * 
        FROM TABLE(MODEL_MONITOR_DRIFT_METRIC(
            'COCO_MORTGAGE_LENDING_ML.MODELS.MORTGAGE_MODEL_MONITOR',
            'PSI',
            '{feature}',
            'DAY',
            DATEADD('day', -{days}, CURRENT_TIMESTAMP())::TIMESTAMP_NTZ,
            CURRENT_TIMESTAMP()::TIMESTAMP_NTZ
        ))
        ORDER BY TIMESTAMP_START
        """
        return _session.sql(sql).to_pandas()
    except Exception as e:
        st.warning(f"Could not fetch drift for {feature}: {str(e)[:100]}")
        return pd.DataFrame()

@st.cache_data(ttl=300)
def get_prediction_summary(_session, days: int = 30) -> pd.DataFrame:
    """Fetch daily prediction summary."""
    sql = f"""
    SELECT
        DATE_TRUNC('day', PREDICTION_TS) AS PREDICTION_DATE,
        COUNT(*) AS TOTAL_PREDICTIONS,
        SUM(CASE WHEN PREDICTED_CLASS_NUM = 1 THEN 1 ELSE 0 END) AS APPROVED_COUNT,
        SUM(CASE WHEN PREDICTED_CLASS_NUM = 0 THEN 1 ELSE 0 END) AS DENIED_COUNT,
        ROUND(AVG(APPROVAL_PROBABILITY), 4) AS AVG_APPROVAL_PROB,
        ROUND(STDDEV(APPROVAL_PROBABILITY), 4) AS STDDEV_APPROVAL_PROB
    FROM PREDICTIONS.MORTGAGE_PREDICTIONS_MONITORING
    WHERE PREDICTION_TS >= DATEADD('day', -{days}, CURRENT_TIMESTAMP())
    GROUP BY DATE_TRUNC('day', PREDICTION_TS)
    ORDER BY PREDICTION_DATE
    """
    try:
        return _session.sql(sql).to_pandas()
    except Exception as e:
        st.warning(f"Could not fetch prediction summary: {str(e)[:100]}")
        return pd.DataFrame()

@st.cache_data(ttl=300)
def get_county_fairness(_session) -> pd.DataFrame:
    """Fetch approval rates by county for fairness monitoring."""
    sql = """
    SELECT
        COUNTY_NAME,
        COUNT(*) AS TOTAL_APPLICATIONS,
        SUM(CASE WHEN PREDICTED_CLASS_NUM = 1 THEN 1 ELSE 0 END) AS APPROVED_COUNT,
        SUM(CASE WHEN PREDICTED_CLASS_NUM = 0 THEN 1 ELSE 0 END) AS DENIED_COUNT,
        ROUND(SUM(CASE WHEN PREDICTED_CLASS_NUM = 1 THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) AS APPROVAL_RATE_PCT,
        ROUND(AVG(APPROVAL_PROBABILITY), 4) AS AVG_APPROVAL_PROB,
        ROUND(AVG(LOAN_AMOUNT_000S), 2) AS AVG_LOAN_AMOUNT,
        ROUND(AVG(APPLICANT_INCOME_000S), 2) AS AVG_INCOME
    FROM PREDICTIONS.MORTGAGE_PREDICTIONS_MONITORING
    GROUP BY COUNTY_NAME
    HAVING COUNT(*) >= 10
    ORDER BY TOTAL_APPLICATIONS DESC
    """
    try:
        return _session.sql(sql).to_pandas()
    except Exception as e:
        st.warning(f"Could not fetch county data: {str(e)[:100]}")
        return pd.DataFrame()

@st.cache_data(ttl=60)  # Cache for 1 minute
def get_recent_alerts(_session, days: int = 7) -> pd.DataFrame:
    """Fetch recent alerts from alert log."""
    sql = f"""
    SELECT
        ALERT_ID,
        ALERT_NAME,
        ALERT_TIME,
        ALERT_MESSAGE,
        SEVERITY,
        ACKNOWLEDGED,
        ACKNOWLEDGED_BY
    FROM MONITORING.ALERT_LOG
    WHERE ALERT_TIME >= DATEADD('day', -{days}, CURRENT_TIMESTAMP())
    ORDER BY ALERT_TIME DESC
    """
    try:
        return _session.sql(sql).to_pandas()
    except Exception as e:
        return pd.DataFrame()

# -----------------------------------------------------------------------------
# Dashboard Components
# -----------------------------------------------------------------------------

def render_metric_card(title: str, value: str, delta: str = None, delta_color: str = "normal"):
    """Render a metric card with optional delta."""
    st.metric(label=title, value=value, delta=delta, delta_color=delta_color)

def render_performance_overview(session):
    """Render performance metrics overview."""
    st.subheader("Model Performance Metrics")
    
    # Targets from PRD
    TARGETS = {
        "AUC": 0.85,
        "ACCURACY": 0.85,
        "PRECISION": 0.70,
        "RECALL": 0.65
    }
    
    cols = st.columns(4)
    metrics = ["AUC", "ACCURACY", "PRECISION", "RECALL"]
    
    for i, metric in enumerate(metrics):
        with cols[i]:
            df = get_performance_metrics(session, metric, 7)
            if not df.empty and 'VALUE' in df.columns:
                current_value = df['VALUE'].iloc[-1] if len(df) > 0 else None
                if current_value is not None:
                    target = TARGETS.get(metric, 0.80)
                    status = "✅" if current_value >= target else "⚠️"
                    delta = f"{(current_value - target) * 100:.1f}% vs target"
                    delta_color = "normal" if current_value >= target else "inverse"
                    st.metric(
                        label=f"{status} {metric}",
                        value=f"{current_value:.4f}",
                        delta=delta,
                        delta_color=delta_color
                    )
                else:
                    st.metric(label=metric, value="N/A")
            else:
                st.metric(label=metric, value="Pending")

def render_performance_trend(session, days: int):
    """Render performance trend chart."""
    st.subheader("Performance Trend")
    
    metrics_to_plot = ["AUC", "ACCURACY"]
    all_data = []
    
    for metric in metrics_to_plot:
        df = get_performance_metrics(session, metric, days)
        if not df.empty:
            df['METRIC'] = metric
            all_data.append(df)
    
    if all_data:
        combined = pd.concat(all_data, ignore_index=True)
        fig = px.line(
            combined,
            x='TIMESTAMP_START',
            y='VALUE',
            color='METRIC',
            title='Model Performance Over Time',
            markers=True
        )
        fig.add_hline(y=0.85, line_dash="dash", line_color="red", annotation_text="Target: 0.85")
        fig.add_hline(y=0.78, line_dash="dot", line_color="orange", annotation_text="Critical: 0.78")
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Performance metrics will appear after the model monitor refreshes.")

def render_drift_analysis(session, days: int):
    """Render drift analysis section."""
    st.subheader("Feature Drift Analysis (PSI)")
    
    features = ["LOAN_AMOUNT_000S", "APPLICANT_INCOME_000S", "LOAN_TO_INCOME_RATIO"]
    
    cols = st.columns(len(features))
    for i, feature in enumerate(features):
        with cols[i]:
            df = get_drift_metrics(session, feature, days)
            if not df.empty and 'VALUE' in df.columns:
                latest_psi = df['VALUE'].iloc[-1] if len(df) > 0 else None
                if latest_psi is not None:
                    # PSI interpretation
                    if latest_psi < 0.1:
                        status = "🟢"
                        interpretation = "No drift"
                    elif latest_psi < 0.2:
                        status = "🟡"
                        interpretation = "Moderate drift"
                    elif latest_psi < 0.25:
                        status = "🟠"
                        interpretation = "Significant drift"
                    else:
                        status = "🔴"
                        interpretation = "Critical drift"
                    
                    st.metric(
                        label=f"{status} {feature.replace('_', ' ').title()}",
                        value=f"PSI: {latest_psi:.4f}",
                        delta=interpretation,
                        delta_color="off"
                    )
            else:
                st.metric(label=feature, value="Pending")
    
    # PSI trend chart
    all_drift = []
    for feature in features:
        df = get_drift_metrics(session, feature, days)
        if not df.empty:
            df['FEATURE'] = feature
            all_drift.append(df)
    
    if all_drift:
        combined = pd.concat(all_drift, ignore_index=True)
        fig = px.line(
            combined,
            x='TIMESTAMP_START',
            y='VALUE',
            color='FEATURE',
            title='Feature Drift (PSI) Over Time',
            markers=True
        )
        fig.add_hline(y=0.2, line_dash="dash", line_color="orange", annotation_text="Warning: 0.2")
        fig.add_hline(y=0.25, line_dash="dot", line_color="red", annotation_text="Critical: 0.25")
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)
    
    # PSI interpretation guide
    with st.expander("PSI Interpretation Guide"):
        st.markdown("""
        | PSI Value | Interpretation | Action |
        |-----------|---------------|--------|
        | < 0.1 | No significant shift | Continue monitoring |
        | 0.1 - 0.2 | Moderate shift | Monitor closely |
        | 0.2 - 0.25 | Significant shift | Investigate root cause |
        | > 0.25 | Critical shift | Consider retraining |
        """)

def render_prediction_volume(session, days: int):
    """Render prediction volume and distribution."""
    st.subheader("Prediction Volume & Distribution")
    
    df = get_prediction_summary(session, days)
    
    if not df.empty:
        col1, col2 = st.columns(2)
        
        with col1:
            # Volume trend
            fig = px.bar(
                df,
                x='PREDICTION_DATE',
                y='TOTAL_PREDICTIONS',
                title='Daily Prediction Volume',
                color_discrete_sequence=['#4A90D9']
            )
            fig.update_layout(height=350)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Approval/Denial distribution
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=df['PREDICTION_DATE'],
                y=df['APPROVED_COUNT'],
                name='Approved',
                fill='tozeroy',
                stackgroup='one',
                line=dict(color='green')
            ))
            fig.add_trace(go.Scatter(
                x=df['PREDICTION_DATE'],
                y=df['DENIED_COUNT'],
                name='Denied',
                fill='tozeroy',
                stackgroup='one',
                line=dict(color='red')
            ))
            fig.update_layout(title='Approval vs Denial Trend', height=350)
            st.plotly_chart(fig, use_container_width=True)
        
        # Summary stats
        total_preds = df['TOTAL_PREDICTIONS'].sum()
        total_approved = df['APPROVED_COUNT'].sum()
        approval_rate = (total_approved / total_preds * 100) if total_preds > 0 else 0
        
        st.markdown(f"""
        **Summary (Last {days} days):**
        - Total Predictions: **{total_preds:,}**
        - Approved: **{total_approved:,}** ({approval_rate:.1f}%)
        - Denied: **{total_preds - total_approved:,}** ({100 - approval_rate:.1f}%)
        """)
    else:
        st.info("No prediction data available for the selected period.")

def render_fairness_tab(session):
    """Render fairness monitoring tab."""
    st.subheader("Fairness Monitoring by County")
    
    df = get_county_fairness(session)
    
    if not df.empty:
        # Calculate overall stats
        overall_approval = df['APPROVAL_RATE_PCT'].mean()
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Bar chart of approval rates
            df_sorted = df.sort_values('TOTAL_APPLICATIONS', ascending=False).head(15)
            
            fig = px.bar(
                df_sorted,
                x='COUNTY_NAME',
                y='APPROVAL_RATE_PCT',
                title='Approval Rate by County (Top 15 by Volume)',
                color='APPROVAL_RATE_PCT',
                color_continuous_scale=['red', 'yellow', 'green'],
                range_color=[40, 90]
            )
            fig.add_hline(
                y=overall_approval,
                line_dash="dash",
                line_color="blue",
                annotation_text=f"Overall: {overall_approval:.1f}%"
            )
            fig.update_layout(height=450, xaxis_tickangle=-45)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("### Fairness Metrics")
            st.metric("Overall Approval Rate", f"{overall_approval:.1f}%")
            st.metric("Rate Std Dev", f"{df['APPROVAL_RATE_PCT'].std():.2f}%")
            st.metric("Min Rate", f"{df['APPROVAL_RATE_PCT'].min():.1f}%")
            st.metric("Max Rate", f"{df['APPROVAL_RATE_PCT'].max():.1f}%")
            
            # Flag counties with >15% deviation
            flagged = df[abs(df['APPROVAL_RATE_PCT'] - overall_approval) > 15]
            if len(flagged) > 0:
                st.warning(f"⚠️ {len(flagged)} counties have >15% deviation")
        
        # Detailed table
        with st.expander("View All Counties"):
            st.dataframe(
                df.style.background_gradient(subset=['APPROVAL_RATE_PCT'], cmap='RdYlGn'),
                use_container_width=True
            )
    else:
        st.info("No county data available.")

def render_alerts_tab(session):
    """Render alerts management tab."""
    st.subheader("Alert Management")
    
    col1, col2 = st.columns([3, 1])
    
    with col2:
        days = st.selectbox("Show alerts from last", [7, 14, 30], index=0)
    
    df = get_recent_alerts(session, days)
    
    if not df.empty:
        # Alert summary
        critical_count = len(df[df['SEVERITY'] == 'CRITICAL'])
        warning_count = len(df[df['SEVERITY'] == 'WARNING'])
        unack_count = len(df[df['ACKNOWLEDGED'] == False])
        
        cols = st.columns(4)
        cols[0].metric("Total Alerts", len(df))
        cols[1].metric("🔴 Critical", critical_count)
        cols[2].metric("🟡 Warning", warning_count)
        cols[3].metric("Unacknowledged", unack_count)
        
        # Alert table
        st.dataframe(
            df,
            column_config={
                "SEVERITY": st.column_config.TextColumn("Severity"),
                "ALERT_TIME": st.column_config.DatetimeColumn("Time", format="YYYY-MM-DD HH:mm"),
                "ACKNOWLEDGED": st.column_config.CheckboxColumn("Ack")
            },
            use_container_width=True
        )
    else:
        st.success("No alerts in the selected period.")
    
    # Alert thresholds reference
    with st.expander("Alert Thresholds (from PRD)"):
        st.markdown("""
        | Alert | Threshold | Severity |
        |-------|-----------|----------|
        | AUC-ROC < 0.82 | Performance Warning | WARNING |
        | AUC-ROC < 0.78 | Performance Critical | CRITICAL |
        | PSI > 0.2 | Drift Detected | WARNING |
        | PSI > 0.25 | Critical Drift | CRITICAL |
        | Volume +/- 50% | Volume Anomaly | WARNING |
        """)

# -----------------------------------------------------------------------------
# Main Dashboard
# -----------------------------------------------------------------------------

def main():
    # Header
    st.title("📊 ML Observability Dashboard")
    st.markdown("### Mortgage Lending Prediction Model Monitoring")
    
    # Sidebar
    with st.sidebar:
        st.image("https://www.snowflake.com/wp-content/themes/snowflake/assets/img/brand-guidelines/logo-sno-blue-example.svg", width=200)
        st.markdown("---")
        
        st.markdown("**Model Information**")
        st.text("Model: MORTGAGE_LENDING_XGBOOST")
        st.text("Version: v2")
        st.text("Monitor: MORTGAGE_MODEL_MONITOR")
        
        st.markdown("---")
        
        # Time range selector
        days = st.selectbox(
            "Time Range",
            options=[7, 14, 30, 60, 90],
            index=2,
            format_func=lambda x: f"Last {x} days"
        )
        
        # Refresh button
        if st.button("🔄 Refresh Data"):
            st.cache_data.clear()
            st.rerun()
        
        st.markdown("---")
        st.markdown("**Links**")
        st.markdown("[📚 Runbooks](../docs/runbooks)")
        st.markdown("[📖 PRD](../docs/PRD_Mortgage_Lending_Prediction.md)")
    
    # Get session
    try:
        session = get_session()
    except Exception as e:
        st.error(f"Could not connect to Snowflake: {e}")
        st.info("Please configure environment variables for Snowflake connection.")
        return
    
    # Main content tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📈 Overview",
        "🔄 Drift Analysis", 
        "📊 Predictions",
        "⚖️ Fairness",
        "🚨 Alerts"
    ])
    
    with tab1:
        render_performance_overview(session)
        st.markdown("---")
        render_performance_trend(session, days)
    
    with tab2:
        render_drift_analysis(session, days)
    
    with tab3:
        render_prediction_volume(session, days)
    
    with tab4:
        render_fairness_tab(session)
    
    with tab5:
        render_alerts_tab(session)
    
    # Footer
    st.markdown("---")
    st.markdown(
        f"*Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | "
        f"Data refreshed every 5 minutes | Powered by Snowflake ML Observability*"
    )

if __name__ == "__main__":
    main()
