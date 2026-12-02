"""Streamlit dashboard for the DRL portfolio agent.

    streamlit run app.py
"""

import os

import pandas as pd
import plotly.express as px
import streamlit as st

from config import MODEL_PATH, PLOT_PATH, TEST_DATA_PATH

st.set_page_config(page_title="DRL Portfolio Allocator", page_icon="📈", layout="wide")
st.title("📈 Deep RL Portfolio Allocation — NIFTY 50")
st.caption("A PPO agent with a CNN feature extractor that allocates capital across "
           "NIFTY 50 stocks and cash.")

if not os.path.exists(MODEL_PATH):
    st.error(f"No trained model found at `{MODEL_PATH}`. Run `python data_utils.py` "
             "and `python train.py` first.")
    st.stop()

from evaluate import run_clean_evaluation  # noqa: E402  (imports after the model check)
from serve_model import get_allocation_for_latest_row  # noqa: E402

tab_alloc, tab_backtest = st.tabs(["Recommended allocation", "Backtest"])

with tab_alloc:
    uploaded = st.file_uploader(
        "Upload a processed CSV (same format as test_data_scaled.csv). "
        "Leave empty to use the built-in test set.", type="csv")
    source = uploaded if uploaded else (TEST_DATA_PATH if os.path.exists(TEST_DATA_PATH) else None)

    if source is None:
        st.info("Upload a CSV or run `python data_utils.py` to create the test set.")
    else:
        df = pd.read_csv(source, index_col='Date', parse_dates=True)
        st.write(f"Using data up to **{df.index[-1].date()}** ({len(df)} rows).")
        allocation = get_allocation_for_latest_row(df)

        top = allocation[allocation['Weight'] > 0.005]
        col1, col2 = st.columns([2, 1])
        with col1:
            st.plotly_chart(px.pie(top, names='Asset', values='Weight', hole=0.4,
                                   title="Allocation (positions > 0.5%)"),
                            width='stretch')
        with col2:
            st.dataframe(allocation.style.format({'Weight': '{:.2%}'}),
                         width='stretch', height=450)

with tab_backtest:
    if st.button("Run backtest on the test period", type="primary"):
        with st.spinner("Running backtest..."):
            results, metrics = run_clean_evaluation(show_plot=False)
        st.success("Backtest complete.")
        st.image(PLOT_PATH)
        st.dataframe(metrics.style.format('{:.3f}'), width='stretch')
