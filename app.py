"""StockSense Streamlit entry point."""
from dataclasses import replace
from datetime import date

import streamlit as st

from src.data_loader import load_prices
from src.models import NAMES
from src.plots import confusion_chart, price_chart
from src.train import Config, Result, read_config, research
import pandas as pd


@st.cache_data(show_spinner=False, max_entries=6)
def run(cfg: Config) -> tuple[pd.DataFrame, Result]:
    """Reuse identical runs when switching charts and model views."""
    bars = load_prices(cfg.ticker, cfg.start, cfg.end, cfg.data_dir)
    return bars, research(bars, cfg)


def main() -> None:
    """Render historical holdout signals, benchmark results and simulated returns."""
    st.set_page_config(page_title="StockSense", layout="wide")
    cfg = read_config()
    st.title("StockSense")
    st.caption("Next-session direction research · Educational purposes only, not financial advice.")
    with st.sidebar.form("history"):
        st.header("Market history")
        ticker = st.text_input("Yahoo Finance ticker", cfg.ticker, help="Examples: RELIANCE.NS, ^NSEI, AAPL")
        start = st.date_input("Start", date.fromisoformat(cfg.start), min_value=date(1970, 1, 1))
        end = st.date_input("End (exclusive)", date.fromisoformat(cfg.end), min_value=date(1970, 1, 1))
        st.form_submit_button("Run analysis", type="primary")
    cfg = replace(cfg, ticker=ticker.strip().upper(), start=start.isoformat(), end=end.isoformat())
    try:
        with st.spinner("Fitting four models across chronological folds…"):
            bars, result = run(cfg)
    except (ValueError, OSError) as exc:
        st.error(str(exc))
        return
    name = st.sidebar.selectbox("Model", NAMES)
    chosen = st.sidebar.multiselect("Indicators", result.features.columns, default=["SMA 20", "BB upper", "BB lower"])
    hold = result.predictions.query("Period == 'Holdout'")
    st.subheader(f"{cfg.ticker} · {name}")
    st.caption(f"Holdout signals from {hold.index.min():%d %b %Y} to {hold.index.max():%d %b %Y}. "
               "Markers show the signal at close. Trades execute at the following open.")
    chart = st.container()
    st.subheader("Trade log")
    trades = result.trades.loc[result.trades.index == name].reset_index(drop=True)
    selected = None
    if trades.empty:
        st.caption("The model held cash throughout this holdout.")
    else:
        st.caption("Select a row to zoom to its entry and exit. Clear the selection for the full holdout.")
        formats = {col: st.column_config.DateColumn(format="YYYY-MM-DD")
                   for col in ("Signal date", "Entry date", "Exit date")}
        for col in ("Entry price", "Exit price"):
            formats[col] = st.column_config.NumberColumn(format="%.2f")
        shown = trades.copy()
        shown["Net return (%)"] = 100 * shown.pop("Net return")
        formats["Net return (%)"] = st.column_config.NumberColumn(format="%.2f")
        formats["PnL per starting unit"] = st.column_config.NumberColumn(format="%.4f")
        event = st.dataframe(shown, hide_index=True, column_config=formats,
                             selection_mode="single-row", on_select="rerun",
                             key=f"trades-{cfg.ticker}-{cfg.start}-{cfg.end}-{name}")
        if event.selection.rows:
            selected = trades.iloc[event.selection.rows[0]]
    chart.plotly_chart(price_chart(bars, result.features, chosen, hold[name], selected),
                       use_container_width=True)
    metrics, strategy = st.tabs(["Model evaluation", "Strategy performance"])
    with metrics:
        st.dataframe(result.comparison.round(3), use_container_width=True)
        left, right = st.columns(2)
        left.subheader("Holdout confusion matrix")
        left.plotly_chart(confusion_chart(result.comparison.loc[("Holdout", name)]), use_container_width=True)
        if name in result.importance:
            right.subheader("Feature importance")
            right.bar_chart(result.importance[name].nlargest(10), horizontal=True)
    with strategy:
        st.subheader("Growth of one unit invested")
        st.line_chart(result.equity[[name, "Buy and hold"]])
        st.caption(f"One-way commission {cfg.commission_bps} bps plus slippage {cfg.slippage_bps} bps.")
        display = result.performance.loc[[name, "Buy and hold"]]
        formats = {key: "{:.2%}" for key in display if key not in ("Sharpe", "Trades")}
        st.dataframe(display.style.format({**formats, "Sharpe": "{:.2f}", "Trades": "{:.0f}"}, na_rep="—"))


if __name__ == "__main__":
    main()
