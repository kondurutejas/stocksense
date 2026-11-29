"""Interactive charts shared by the dashboard and exploration notebook."""
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def price_chart(bars: pd.DataFrame, features: pd.DataFrame, chosen: list[str],
                probabilities: pd.Series, trade: pd.Series | None = None) -> go.Figure:
    """Show signal dates and give lower-panel indicators their own scale."""
    lower = [n for n in chosen if not n.startswith(("SMA", "EMA", "BB "))]
    fig = make_subplots(rows=1 + len(lower), cols=1, shared_xaxes=True, vertical_spacing=0.02,
                        row_heights=[4] + [1] * len(lower))
    last = bars.index.get_loc(probabilities.index[-1])
    first = bars.index.get_loc(probabilities.index[0])
    bars = bars.iloc[first:last + 2]
    if trade is not None:
        first = max(0, bars.index.get_loc(trade["Signal date"]) - 5)
        last = bars.index.get_loc(trade["Exit date"]) + 6
        bars = bars.iloc[first:last]
        probabilities = probabilities.loc[bars.index[0]:bars.index[-1]]
    fig.add_trace(go.Candlestick(x=bars.index, open=bars.Open, high=bars.High, low=bars.Low,
                                 close=bars.Close, name="Adjusted OHLC"), row=1, col=1)
    for name in chosen:
        series = features[name].reindex(bars.index)
        row = lower.index(name) + 2 if name in lower else 1
        fig.add_trace(go.Scatter(x=series.index, y=series, name=name, mode="lines"), row=row, col=1)
    for up, label, symbol, color in [(True, "Up", "triangle-up", "#168664"),
                                     (False, "Down / flat", "triangle-down", "#cb644d")]:
        dates = probabilities.index[probabilities.ge(0.5) == up]
        fig.add_trace(go.Scatter(x=dates, y=bars.loc[dates, "Low" if up else "High"], name=label,
                                 mode="markers", marker=dict(symbol=symbol, color=color, size=7),
                                 customdata=probabilities.loc[dates],
                                 hovertemplate="%{x|%Y-%m-%d} · P(up) %{customdata:.1%}"), row=1, col=1)
    if trade is not None:
        fig.add_vrect(x0=trade["Entry date"], x1=trade["Exit date"], fillcolor="#4786c6",
                      opacity=0.12, line_width=0, row=1, col=1)
        for side, symbol in [("Entry", "diamond"), ("Exit", "x")]:
            fig.add_trace(go.Scatter(x=[trade[f"{side} date"]], y=[trade[f"{side} price"]],
                                     name=side, mode="markers", marker=dict(color="#164780", size=13,
                                                                          symbol=symbol)), row=1, col=1)
    fig.update_layout(height=510 + 110 * len(lower), xaxis_rangeslider_visible=False,
                      legend_orientation="h", margin=dict(l=10, r=10, t=10, b=10))
    return fig


def confusion_chart(row: pd.Series) -> go.Figure:
    """Display counts with actual classes on rows and predictions on columns."""
    counts = [[row.TN, row.FP], [row.FN, row.TP]]
    fig = go.Figure(go.Heatmap(z=counts, x=["Down / flat", "Up"], y=["Down / flat", "Up"],
                               colorscale="Blues", texttemplate="%{z:.0f}", showscale=False))
    fig.update_layout(xaxis_title="Predicted", yaxis_title="Actual", yaxis_autorange="reversed", height=330)
    return fig
