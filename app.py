from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Fraud Risk | Big Data Analytics",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
VALIDATION_PATH = BASE_DIR / "data" / "processed" / "validation_predictions.csv"
TEST_PATH = BASE_DIR / "data" / "processed" / "test_predictions.csv"

DEFAULT_THRESHOLD = 0.35

# Palette
BLUE = "#2F80ED"
AMBER = "#F2A33A"
RED = "#E5484D"
GREEN = "#2FB67C"
PURPLE = "#8E6CEF"
GREY = "#8A94A6"

# ==================================================
# 2. DESIGN
# ==================================================

st.markdown(
    """
<style>
    .block-container {padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1450px;}
    #MainMenu {visibility: hidden;} footer {visibility: hidden;}

    .hero {
        padding: 30px 34px; border-radius: 18px; margin-bottom: 18px;
        background: linear-gradient(120deg, #0F1B33 0%, #17315C 55%, #1E4E8C 100%);
        border: 1px solid rgba(255,255,255,0.08);
    }
    .hero-label {color: #8FB8F2; font-size: 0.85rem; font-weight: 600; margin-bottom: 6px;}
    .hero-title {color: #FFFFFF; font-size: 2.5rem; font-weight: 780; letter-spacing: -1px; line-height: 1.1;}
    .hero-sub {color: #C5D3EA; font-size: 1.02rem; margin-top: 10px; max-width: 760px;}

    .story {
        padding: 18px 20px; border-radius: 14px; height: 100%;
        border: 1px solid rgba(128,128,128,0.22);
        background: rgba(128,128,128,0.05);
    }
    .story-title {font-weight: 750; font-size: 1.02rem; margin-bottom: 6px;}
    .story-body {font-size: 0.93rem; line-height: 1.5; opacity: 0.92;}
    .story.problem {border-left: 5px solid #E5484D;}
    .story.data {border-left: 5px solid #2F80ED;}
    .story.outcome {border-left: 5px solid #2FB67C;}

    .risk-card {
        padding: 18px; border-radius: 14px; height: 100%;
        border: 1px solid rgba(128,128,128,0.22);
        background: rgba(128,128,128,0.05);
    }
    .risk-card h4 {margin: 0 0 8px 0; font-size: 1.02rem;}
    .risk-card p {font-size: 0.9rem; line-height: 1.5; margin: 0 0 8px 0;}
    .risk-card .control {font-size: 0.86rem; color: #2FB67C; font-weight: 600;}

    .reading {
        border-left: 4px solid #F2A33A; padding: 8px 14px; margin: 6px 0 14px 0;
        font-size: 0.9rem; background: rgba(242,163,58,0.08); border-radius: 0 8px 8px 0;
    }
    .small-note {color: #8A94A6; font-size: 0.82rem;}

    div[data-testid="stMetric"] {
        background-color: rgba(128,128,128,0.06);
        border: 1px solid rgba(128,128,128,0.18);
        padding: 14px 16px; border-radius: 12px;
    }
    div[data-testid="stMetricValue"] {font-weight: 750;}
    button[data-baseweb="tab"] {font-size: 1rem; font-weight: 600;}
</style>
""",
    unsafe_allow_html=True,
)

# ==================================================
# 3. LOAD DATA
# ==================================================


@st.cache_data
def load_data(path):
    return pd.read_csv(path)


if not VALIDATION_PATH.exists() or not TEST_PATH.exists():
    st.error(
        "Evaluation files are missing. Please export validation_predictions.csv "
        "and test_predictions.csv from your notebook into data/processed/."
    )
    st.stop()

validation_df = load_data(VALIDATION_PATH)
test_df = load_data(TEST_PATH)

required_columns = {"actual", "probability", "amount"}

for name, data in [("Validation", validation_df), ("Test", test_df)]:
    if not required_columns.issubset(data.columns):
        st.error(
            f"{name} file is missing required columns: {sorted(required_columns)}.")
        st.stop()
    if data[list(required_columns)].isna().any().any():
        st.error(f"{name} file contains missing values.")
        st.stop()
    if not data["actual"].isin([0, 1]).all():
        st.error(f"{name} actual labels must contain only 0 and 1.")
        st.stop()
    if not data["probability"].between(0, 1).all():
        st.error(f"{name} probabilities must be between 0 and 1.")
        st.stop()

# ==================================================
# 4. HELPER FUNCTIONS
# ==================================================

try:
    _major, _minor = (int(x) for x in st.__version__.split(".")[:2])
    NEW_WIDTH_API = (_major, _minor) >= (1, 50)
except Exception:
    NEW_WIDTH_API = False


def show(fig, height=None):
    """Display a Plotly figure with a clean, theme-friendly layout."""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(orientation="h", yanchor="bottom",
                    y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(
        showgrid=True, gridcolor="rgba(128,128,128,0.15)", zeroline=False)
    fig.update_yaxes(
        showgrid=True, gridcolor="rgba(128,128,128,0.15)", zeroline=False)
    if height:
        fig.update_layout(height=height)
    if NEW_WIDTH_API:
        st.plotly_chart(fig, width="stretch")
    else:
        st.plotly_chart(fig, use_container_width=True)


def reading(text):
    st.markdown(f'<div class="reading">{text}</div>', unsafe_allow_html=True)


def money(value):
    return f"{value:,.0f}"


def evaluate(data, threshold):
    """Confusion matrix, classic metrics and fraud value caught at a threshold."""
    a = data["actual"].to_numpy()
    p = data["probability"].to_numpy()
    amt = data["amount"].to_numpy()
    pred = p >= threshold

    tp = int((pred & (a == 1)).sum())
    fp = int((pred & (a == 0)).sum())
    fn = int((~pred & (a == 1)).sum())
    tn = int((~pred & (a == 0)).sum())

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / \
        (precision + recall) if (precision + recall) else 0.0
    total_fraud_amount = amt[a == 1].sum()
    value_caught = amt[(a == 1) & pred].sum() / \
        total_fraud_amount if total_fraud_amount else 0.0

    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "accuracy": (tp + tn) / len(a),
        "precision": precision, "recall": recall, "f1": f1,
        "value_caught": value_caught,
    }


@st.cache_data
def threshold_table(actual, prob, amount):
    """Pre-compute confusion counts and missed fraud amount for 99 thresholds."""
    grid = np.round(np.arange(0.01, 1.0, 0.01), 2)
    is_fraud = actual == 1
    rows = []
    for t in grid:
        pred = prob >= t
        rows.append(
            (
                t,
                int((pred & is_fraud).sum()),
                int((pred & ~is_fraud).sum()),
                int((~pred & is_fraud).sum()),
                float(amount[is_fraud & ~pred].sum()),
            )
        )
    table = pd.DataFrame(
        rows, columns=["threshold", "tp", "fp", "fn", "missed_amount"])
    with np.errstate(divide="ignore", invalid="ignore"):
        table["precision"] = np.where(
            table.tp + table.fp > 0, table.tp / (table.tp + table.fp), 0.0)
        table["recall"] = np.where(
            table.tp + table.fn > 0, table.tp / (table.tp + table.fn), 0.0)
        denom = table.precision + table.recall
        table["f1"] = np.where(
            denom > 0, 2 * table.precision * table.recall / denom, 0.0)
    return table


def population_stability_index(reference, current, bins=10):
    """PSI between two score distributions (reference = validation, current = test)."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_share = np.histogram(reference, edges)[0] / len(reference)
    cur_share = np.histogram(current, edges)[0] / len(current)
    ref_share = np.clip(ref_share, 1e-6, None)
    cur_share = np.clip(cur_share, 1e-6, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


val_a = validation_df["actual"].to_numpy()
val_p = validation_df["probability"].to_numpy()
val_amt = validation_df["amount"].to_numpy()
table = threshold_table(val_a, val_p, val_amt)

# ==================================================
# 5. SESSION STATE & SIDEBAR
# ==================================================

st.session_state.setdefault("threshold", DEFAULT_THRESHOLD)
st.session_state.setdefault("fa", 10.0)
st.session_state.setdefault("el_pd", 4.0)
st.session_state.setdefault("el_lgd", 45.0)
st.session_state.setdefault("el_ead", 100000.0)
st.session_state.setdefault("el_int", 6000.0)


def go_optimal():
    cost = table["missed_amount"] + table["fp"] * st.session_state["fa"]
    st.session_state["threshold"] = float(
        table["threshold"].iloc[int(np.argmin(cost.to_numpy()))])


def go_default():
    st.session_state["threshold"] = DEFAULT_THRESHOLD


def load_slide5():
    st.session_state["el_pd"] = 4.0
    st.session_state["el_lgd"] = 45.0
    st.session_state["el_ead"] = 100000.0
    st.session_state["el_int"] = 6000.0


with st.sidebar:
    st.markdown("## 🛡️ Fraud Risk")
    st.caption("Big Data & Risk Analytics")
    st.divider()

    st.markdown("### Decision settings")

    threshold = st.slider(
        "Block threshold",
        min_value=0.01, max_value=0.99, step=0.01, key="threshold",
        help="Transactions with a fraud probability equal to or above this value are blocked.",
    )

    b1, b2 = st.columns(2)
    b1.button("Best threshold", on_click=go_optimal, use_container_width=True,
              help="Jump to the threshold with the lowest total cost.")
    b2.button("Reset to 0.35", on_click=go_default, use_container_width=True)

    false_alarm_cost = st.slider(
        "Cost of one false alarm",
        min_value=0.0, max_value=100.0, step=1.0, key="fa",
        help="Illustrative cost of blocking one legitimate transaction.",
    )

    st.divider()
    st.markdown("### Model information")
    st.write("**Algorithm:** Random Forest")
    st.write("**Final threshold:** 0.35")
    st.write("**Evaluation:** untouched holdout test set")
    st.write(f"**Validation rows:** {len(validation_df):,}")
    st.write(f"**Test rows:** {len(test_df):,}")

    st.divider()
    with st.expander("Demo guide (90 seconds)"):
        st.markdown(
            """
1. Read the four headline results at the top.
2. Move **Block threshold**: more frauds caught, more good clients blocked.
3. Change **Cost of one false alarm**, then click **Best threshold**: the optimum moves.
4. Open **Expected loss** and click **Load slide 5 example**.
            """
        )
    st.caption("Academic project | Big Data and Risk Management")

# ==================================================
# 6. HEADER + PROBLEM / DATA / OUTCOME
# ==================================================

test_final = evaluate(test_df, DEFAULT_THRESHOLD)
test_a = test_df["actual"].to_numpy()
test_p = test_df["probability"].to_numpy()
test_ap = average_precision_score(test_a, test_p)
test_roc = roc_auc_score(test_a, test_p)

st.markdown(
    """
<div class="hero">
    <div class="hero-label">Intelligent risk management</div>
    <div class="hero-title">Fraud Risk & Analytics Dashboard</div>
    <div class="hero-sub">From reacting after a loss to anticipating it: every card payment gets a
    fraud score, and the decision to block it is an economic choice.</div>
</div>
""",
    unsafe_allow_html=True,
)

c_problem, c_data, c_outcome = st.columns(3)
c_problem.markdown(
    """
<div class="story problem">
    <div class="story-title">Problem</div>
    <div class="story-body">Fraud is rare but costly. A missed fraud loses money. A false alarm blocks an
    honest client and costs trust.</div>
</div>
""",
    unsafe_allow_html=True,
)
c_data.markdown(
    """
<div class="story data">
    <div class="story-title">Data</div>
    <div class="story-body"><b>284,807</b> card transactions over two days, <b>492</b> frauds
    (<b>0.172%</b>). Public ULB and Worldline benchmark, anonymised variables.</div>
</div>
""",
    unsafe_allow_html=True,
)
c_outcome.markdown(
    f"""
<div class="story outcome">
    <div class="story-title">Outcome</div>
    <div class="story-body">At threshold 0.35, on the untouched test set, the model catches
    <b>{test_final['recall']:.1%}</b> of frauds. <b>{test_final['precision']:.1%}</b> of its alerts are
    real frauds, and it protects <b>{test_final['value_caught']:.1%}</b> of the fraud amount.</div>
</div>
""",
    unsafe_allow_html=True,
)

st.write("")
st.markdown("### Model performance at a glance")

o1, o2, o3, o4 = st.columns(4)
o1.metric("Fraud recall", f"{test_final['recall']:.2%}",
          help="Share of real frauds that the model blocks.")
o2.metric("Fraud precision", f"{test_final['precision']:.2%}",
          help="Share of blocked transactions that are real frauds.")
o3.metric("PR-AUC", f"{test_ap:.4f}",
          help="Area under the precision-recall curve. Recommended metric for rare fraud.")
o4.metric("Fraud value caught", f"{test_final['value_caught']:.2%}",
          help="Share of the total fraud amount that is blocked.")

st.caption(
    "Fixed final results on the test set at threshold 0.35. They do not change when you move the "
    "sliders. Accuracy is deliberately not a headline metric: see the Model & Data tab."
)

st.divider()

# ==================================================
# 7. TABS
# ==================================================

tab1, tab2, tab3, tab4 = st.tabs(
    ["Fraud decision", "Expected loss", "Model & data", "When data becomes the risk"]
)

# ==================================================
# TAB 1: FRAUD DECISION
# ==================================================

with tab1:
    st.markdown("### Transaction decision simulator")
    st.write(
        "Move the threshold and the false-alarm cost. Every number below is recomputed live on the "
        "**validation set**."
    )

    idx = int(round(threshold * 100)) - 1
    row = table.iloc[idx]
    m = evaluate(validation_df, threshold)

    cost_curve = table["missed_amount"] + table["fp"] * false_alarm_cost
    current_cost = float(cost_curve.iloc[idx])
    best_idx = int(np.argmin(cost_curve.to_numpy()))
    best_t = float(table["threshold"].iloc[best_idx])
    best_cost = float(cost_curve.iloc[best_idx])
    baseline_cost = float(val_amt[val_a == 1].sum())  # approve everything
    saving = baseline_cost - current_cost
    saving_pct = saving / baseline_cost if baseline_cost > 0 else 0.0

    fraud_mask = val_a == 1
    mean_fraud_amount = float(
        val_amt[fraud_mask].mean()) if fraud_mask.any() else 0.0
    bayes_t = (
        false_alarm_cost / (mean_fraud_amount + false_alarm_cost)
        if (mean_fraud_amount + false_alarm_cost) > 0 else 0.0
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Frauds caught", f"{m['tp']:,}")
    k2.metric("Good clients blocked", f"{m['fp']:,}", delta=f"{m['fp']:,} false alarms",
              delta_color="inverse")
    k3.metric("Frauds missed", f"{m['fn']:,}",
              delta=f"{m['fn']:,} missed", delta_color="inverse")
    k4.metric("Estimated total cost", money(current_cost),
              delta=f"{-saving_pct:.1%} vs no model", delta_color="inverse",
              help="Missed fraud amount + false alarms x cost of one false alarm.")

    s1, s2, s3 = st.columns(3)
    s1.metric("Cost without any model", money(baseline_cost),
              help="If every transaction is approved, the loss equals the total fraud amount.")
    s2.metric("Best threshold (lowest cost)", f"{best_t:.2f}", delta=f"cost {money(best_cost)}",
              delta_color="off")
    s3.metric("Theoretical threshold C / (L + C)", f"{bayes_t:.1%}",
              help="Bayes-optimal threshold if probabilities were perfectly calibrated. "
                   "L = average fraud amount in validation, C = cost of one false alarm.")

    st.caption(
        "Amounts are in dataset amount units. The false-alarm cost is an illustrative assumption. "
        "The empirical best threshold can differ from C / (L + C) because Random Forest scores are "
        "not perfectly calibrated."
    )

    st.divider()

    left, right = st.columns([1.1, 1])

    with left:
        st.markdown("#### Classification outcomes")
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        cm_pct = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
        labels = [[f"{cm[i][j]:,}<br>{cm_pct[i][j]:.2%} of row" for j in range(
            2)] for i in range(2)]
        fig_cm = go.Figure(
            go.Heatmap(
                z=cm_pct,
                x=["Predicted legitimate", "Predicted fraud"],
                y=["Actual legitimate", "Actual fraud"],
                colorscale=[[0, "#EAF1F8"], [1, "#286090"]],
                text=labels, texttemplate="%{text}", textfont={"size": 15},
                showscale=False, hoverinfo="skip",
            )
        )
        fig_cm.update_yaxes(autorange="reversed")
        show(fig_cm, height=330)

    with right:
        st.markdown("#### Detection performance")
        r1, r2, r3 = st.columns(3)
        r1.metric("Precision", f"{m['precision']:.1%}")
        r2.metric("Recall", f"{m['recall']:.1%}")
        r3.metric("F1-score", f"{m['f1']:.1%}")
        st.write("")
        st.info(
            "Higher thresholds reduce false alarms but let more fraud through. Lower thresholds catch "
            "more fraud but block more legitimate clients."
        )
        if m["recall"] >= 0.85:
            st.success(
                "This threshold prioritises fraud detection. Check the number of false alarms before "
                "applying it in a real bank."
            )
        else:
            st.warning(
                "Some fraudulent transactions remain undetected. Ask whether the cost of missed fraud "
                "justifies a lower threshold."
            )

    st.divider()

    st.markdown("### The economics of classification errors")
    st.write(
        "The cost adds the amount of missed frauds and the cost of blocking honest clients. "
        "The best threshold depends on costs, not on accuracy."
    )
    st.latex(
        r"\text{Total cost} = \text{Missed fraud amount} + (\text{False alarms} \times C)")

    fig_cost = go.Figure()
    fig_cost.add_trace(go.Scatter(
        x=table["threshold"], y=table["missed_amount"], name="Missed fraud amount",
        line=dict(color=AMBER, width=2, dash="dot")))
    fig_cost.add_trace(go.Scatter(
        x=table["threshold"], y=table["fp"] * false_alarm_cost, name="False-alarm cost",
        line=dict(color=PURPLE, width=2, dash="dot")))
    fig_cost.add_trace(go.Scatter(
        x=table["threshold"], y=cost_curve, name="Total cost", line=dict(color=BLUE, width=4)))
    fig_cost.add_trace(go.Scatter(
        x=[best_t], y=[best_cost], mode="markers+text", name="Lowest cost",
        marker=dict(color=GREEN, size=15, symbol="star"),
        text=[f"Best: {best_t:.2f}"], textposition="top center"))
    fig_cost.add_trace(go.Scatter(
        x=[threshold], y=[current_cost], mode="markers", name="Current threshold",
        marker=dict(color=RED, size=12, line=dict(color="white", width=2))))
    fig_cost.add_vline(x=threshold, line_dash="dash", line_color=AMBER,
                       annotation_text=f"Current: {threshold:.2f}")
    fig_cost.update_layout(
        title="Estimated cost across decision thresholds",
        hovermode="x unified",
        xaxis_title="Block threshold",
        yaxis_title="Cost (dataset amount units)",
    )
    show(fig_cost, height=440)

    gap = current_cost - best_cost
    if abs(threshold - best_t) < 0.005 or gap <= 0:
        reading("You are at the cost-minimising threshold for this false-alarm cost.")
    else:
        direction = "higher" if threshold > best_t else "lower"
        reading(
            f"Your threshold is {abs(threshold - best_t):.2f} {direction} than the best one "
            f"({best_t:.2f}). It costs <b>{money(gap)}</b> more. Change the false-alarm cost and click "
            f"<b>Best threshold</b>: the minimum moves."
        )

    st.divider()

    d1, d2 = st.columns(2)

    with d1:
        st.markdown("#### Where the model separates fraud from legitimate")
        bins = np.linspace(0, 1, 41)
        centers = (bins[:-1] + bins[1:]) / 2
        h0 = np.histogram(val_p[val_a == 0], bins)[0]
        h1 = np.histogram(val_p[val_a == 1], bins)[0]
        fig_dist = go.Figure()
        fig_dist.add_trace(
            go.Bar(x=centers, y=h0, name="Legitimate", marker_color=BLUE, opacity=0.75))
        fig_dist.add_trace(
            go.Bar(x=centers, y=h1, name="Fraud", marker_color=RED, opacity=0.9))
        fig_dist.update_layout(barmode="overlay", xaxis_title="Predicted fraud probability",
                               yaxis_title="Transactions (log scale)", yaxis_type="log")
        fig_dist.add_vline(x=threshold, line_dash="dash", line_color=AMBER)
        show(fig_dist, height=360)
        reading(
            "Everything to the right of the dashed line is blocked. Fraud (red) sits mostly on the right.")

    with d2:
        st.markdown("#### Precision, recall and F1 by threshold")
        fig_prf = go.Figure()
        fig_prf.add_trace(go.Scatter(x=table["threshold"], y=table["precision"], name="Precision",
                                     line=dict(color=BLUE, width=3)))
        fig_prf.add_trace(go.Scatter(x=table["threshold"], y=table["recall"], name="Recall",
                                     line=dict(color=GREEN, width=3)))
        fig_prf.add_trace(go.Scatter(x=table["threshold"], y=table["f1"], name="F1-score",
                                     line=dict(color=PURPLE, width=2, dash="dash")))
        fig_prf.add_vline(x=threshold, line_dash="dash", line_color=AMBER)
        fig_prf.update_layout(xaxis_title="Block threshold", yaxis_title="Score",
                              yaxis_tickformat=".0%", hovermode="x unified")
        show(fig_prf, height=360)
        reading(
            "Precision and recall move in opposite directions: this is the trade-off behind the threshold.")

# ==================================================
# TAB 2: EXPECTED LOSS
# ==================================================

with tab2:
    st.markdown("### Expected loss and risk-based decisions")
    st.write(
        "Expected loss is the average financial loss of a credit exposure. It supports pricing, "
        "provisioning and the decision to lend."
    )
    st.latex(r"EL = PD \times LGD \times EAD")

    st.button("Load slide 5 example", on_click=load_slide5,
              help="PD 4%, LGD 45%, EAD 100,000, interest 6,000.")

    col1, col2 = st.columns(2)
    with col1:
        pd_pct = st.slider("Probability of Default (PD)", 0.0, 100.0, step=0.5,
                           format="%.1f%%", key="el_pd")
        lgd_pct = st.slider("Loss Given Default (LGD)", 0.0, 100.0, step=1.0,
                            format="%.0f%%", key="el_lgd")
    with col2:
        ead_value = st.number_input(
            "Exposure at Default (EAD)", min_value=0.0, step=5000.0, key="el_ead")
        expected_interest = st.number_input("Expected interest income", min_value=0.0, step=500.0,
                                            key="el_int")

    expected_loss = (pd_pct / 100) * (lgd_pct / 100) * ead_value
    net_benefit = expected_interest - expected_loss
    loss_denominator = (lgd_pct / 100) * ead_value
    breakeven_pd = min(expected_interest / loss_denominator,
                       1.0) if loss_denominator > 0 else 1.0

    st.divider()

    e1, e2, e3, e4 = st.columns(4)
    e1.metric("Expected loss", f"${expected_loss:,.0f}")
    e2.metric("Expected net benefit", f"${net_benefit:,.0f}",
              delta="Worth making" if net_benefit >= 0 else "Loses money",
              delta_color="normal")
    e3.metric("Expected loss rate", f"{(expected_loss / ead_value if ead_value else 0):.2%}",
              help="Expected loss as a share of the exposure.")
    e4.metric("Break-even PD", f"{breakeven_pd:.1%}",
              help="Highest PD at which the expected interest still covers the expected loss.")

    g1, g2 = st.columns([1, 1.2])

    with g1:
        st.markdown("#### From interest to net benefit")
        fig_w = go.Figure(go.Waterfall(
            x=["Interest income", "Expected loss", "Net benefit"],
            measure=["relative", "relative", "total"],
            y=[expected_interest, -expected_loss, 0],
            text=[f"${expected_interest:,.0f}",
                  f"-${expected_loss:,.0f}", f"${net_benefit:,.0f}"],
            textposition="outside",
            increasing=dict(marker=dict(color=GREEN)),
            decreasing=dict(marker=dict(color=RED)),
            totals=dict(marker=dict(color=BLUE)),
            connector=dict(line=dict(color=GREY, width=1)),
        ))
        fig_w.update_layout(showlegend=False, yaxis_title="USD")
        show(fig_w, height=400)

    with g2:
        st.markdown(
            "#### How robust is the decision? Net benefit by PD and LGD")
        pd_axis = np.linspace(0, 20, 41)
        lgd_axis = np.linspace(10, 90, 17)
        z = expected_interest - \
            np.outer(lgd_axis / 100, pd_axis / 100) * ead_value
        fig_h = go.Figure(go.Heatmap(
            z=z, x=pd_axis, y=lgd_axis, colorscale="RdYlGn", zmid=0,
            colorbar=dict(title="Net benefit"),
            hovertemplate="PD %{x:.1f}%<br>LGD %{y:.0f}%<br>Net benefit %{z:,.0f}<extra></extra>",
        ))
        if pd_pct <= 20 and 10 <= lgd_pct <= 90:
            fig_h.add_trace(go.Scatter(
                x=[pd_pct], y=[lgd_pct], mode="markers", name="Your scenario",
                marker=dict(color="white", size=13, line=dict(color="black", width=2))))
        fig_h.update_layout(
            xaxis_title="Probability of Default (%)", yaxis_title="Loss Given Default (%)")
        show(fig_h, height=400)

    reading(
        f"With an exposure of ${ead_value:,.0f}, a PD of {pd_pct:.1f}% and an LGD of {lgd_pct:.0f}%, "
        f"the expected loss is <b>${expected_loss:,.0f}</b>. Green cells are loans that pay for their risk, "
        "red cells are loans that do not."
    )

    st.markdown("#### What this means")
    st.write(
        """
        - **Expected loss** is covered by pricing and provisions. **Unexpected loss**, the variability around it,
          is covered by capital (Basel framework).
        - Big Data mainly improves the **estimate of PD**: better data gives a sharper PD, and a sharper PD gives a
          price closer to the individual risk.
        - It is the same logic as the fraud threshold: compare an expected gain with an expected loss.
        """
    )
    st.info(
        "Illustrative credit-risk calculation. PD, LGD, EAD and the 6,000 interest income are user-defined "
        "assumptions. They are not predictions of the card-fraud Random Forest."
    )

# ==================================================
# TAB 3: MODEL & DATA
# ==================================================

with tab3:
    st.markdown("### Final model evaluation")
    st.write(
        "Results below come from the untouched test set at the final threshold of 0.35.")

    f1c, f2c, f3c, f4c = st.columns(4)
    f1c.metric("Accuracy", f"{test_final['accuracy']:.2%}")
    f2c.metric("Precision", f"{test_final['precision']:.2%}")
    f3c.metric("Recall", f"{test_final['recall']:.2%}")
    f4c.metric("F1-score", f"{test_final['f1']:.2%}")

    f5c, f6c = st.columns(2)
    f5c.metric("PR-AUC (Average Precision)", f"{test_ap:.4f}")
    f6c.metric("ROC-AUC", f"{test_roc:.4f}")

    st.divider()

    st.markdown("#### The accuracy trap")
    fraud_rate_test = float(test_a.mean())
    trap1, trap2, trap3 = st.columns(3)
    trap1.metric("Fraud rate in test set", f"{fraud_rate_test:.3%}")
    trap2.metric("Accuracy of 'everything is legitimate'", f"{1 - fraud_rate_test:.2%}",
                 help="A model that never flags anything.")
    trap3.metric("Frauds caught by that model", "0")
    reading(
        "A model that approves every payment is almost 100% accurate and catches no fraud at all. "
        "This is why we judge the model with precision, recall and PR-AUC, not accuracy."
    )

    st.divider()

    cm_col, pr_col, roc_col = st.columns([1, 1, 1])

    with cm_col:
        st.markdown("#### Final test confusion matrix")
        final_cm = np.array([[test_final["tn"], test_final["fp"]], [
                            test_final["fn"], test_final["tp"]]])
        fig_fcm = go.Figure(go.Heatmap(
            z=final_cm / final_cm.sum(axis=1, keepdims=True).clip(min=1),
            x=["Pred. legitimate", "Pred. fraud"], y=["Actual legitimate", "Actual fraud"],
            colorscale=[[0, "#EAF1F8"], [1, "#286090"]],
            text=[[f"{v:,}" for v in r] for r in final_cm], texttemplate="%{text}",
            textfont={"size": 17}, showscale=False, hoverinfo="skip"))
        fig_fcm.update_yaxes(autorange="reversed")
        show(fig_fcm, height=340)

    with pr_col:
        st.markdown("#### Precision-recall curve")
        prec, rec, _ = precision_recall_curve(test_a, test_p)
        fig_pr = go.Figure()
        fig_pr.add_trace(go.Scatter(x=rec, y=prec, name="Random Forest", line=dict(color=BLUE, width=3),
                                    fill="tozeroy", fillcolor="rgba(47,128,237,0.12)"))
        fig_pr.add_hline(y=fraud_rate_test, line_dash="dot", line_color=GREY,
                         annotation_text="No-skill baseline")
        fig_pr.add_trace(go.Scatter(x=[test_final["recall"]], y=[test_final["precision"]], mode="markers",
                                    name="Threshold 0.35",
                                    marker=dict(color=AMBER, size=14, line=dict(color="white", width=2))))
        fig_pr.update_layout(xaxis_title="Recall", yaxis_title="Precision",
                             xaxis_range=[0, 1], yaxis_range=[0, 1.02])
        show(fig_pr, height=340)

    with roc_col:
        st.markdown("#### ROC curve")
        fpr, tpr, _ = roc_curve(test_a, test_p)
        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, name="Random Forest", line=dict(color=GREEN, width=3),
                                     fill="tozeroy", fillcolor="rgba(47,182,124,0.12)"))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="Random guess",
                                     line=dict(color=GREY, dash="dot")))
        fig_roc.update_layout(xaxis_title="False positive rate", yaxis_title="True positive rate",
                              xaxis_range=[0, 1], yaxis_range=[0, 1.02])
        show(fig_roc, height=340)

    reading(
        "With very rare fraud, the ROC curve looks excellent almost by default. The precision-recall "
        "curve is stricter, and it is the one recommended by the dataset documentation."
    )

    st.markdown("#### Are the probabilities reliable?")
    try:
        frac_pos, mean_pred = calibration_curve(
            test_a, test_p, n_bins=10, strategy="quantile")
        fig_cal = go.Figure()
        fig_cal.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="Perfect calibration",
                                     line=dict(color=GREY, dash="dot")))
        fig_cal.add_trace(go.Scatter(x=mean_pred, y=frac_pos, name="Random Forest", mode="lines+markers",
                                     line=dict(color=PURPLE, width=3), marker=dict(size=9)))
        fig_cal.update_layout(xaxis_title="Mean predicted probability",
                              yaxis_title="Observed fraud frequency")
        cal_left, cal_right = st.columns([1.3, 1])
        with cal_left:
            show(fig_cal, height=340)
        with cal_right:
            st.write(
                "A calibration curve compares the predicted probability with the real frequency of fraud. "
                "The closer to the diagonal, the more the threshold C / (L + C) can be trusted. "
                "Random Forest scores are usually not perfectly calibrated, which is why we choose the "
                "threshold on validation data instead of relying only on the formula."
            )
    except Exception:
        st.caption("Calibration curve unavailable for this dataset.")

    st.divider()

    st.markdown("### Dataset & methodology")
    dd1, dd2, dd3 = st.columns(3)
    dd1.metric("Total transactions", "284,807")
    dd2.metric("Fraud cases", "492")
    dd3.metric("Original fraud rate", "0.1727%")

    dc1, dc2 = st.columns(2)
    with dc1:
        st.markdown("#### Dataset characteristics")
        st.write(
            """
            - **Source:** ULB Machine Learning Group and Worldline.
            - **Period:** two days of European card transactions, September 2013.
            - **Variables:** Time, Amount, V1 to V28 and Class.
            - **Target:** Class = 1 for fraud, Class = 0 for legitimate.
            - **Anonymisation:** V1 to V28 are PCA-transformed features.
            """
        )
    with dc2:
        st.markdown("#### Modeling workflow")
        st.write(
            """
            1. Data understanding and exploratory analysis.
            2. Stratified training, validation and test split.
            3. Comparison of four classification algorithms.
            4. Random Forest selected as the leading model.
            5. Threshold selection on validation data.
            6. Final evaluation on the untouched test set.
            """
        )

    st.warning(
        "Limitations: the data covers only two days in 2013 and is anonymised, so we cannot interpret the "
        "variables or study seasonality. The results demonstrate a method, not current banking fraud "
        "performance. Real deployment needs recent data, independent validation, drift monitoring, "
        "privacy controls and human review."
    )

# ==================================================
# TAB 4: WHEN DATA BECOMES THE RISK
# ==================================================

with tab4:
    st.markdown("### Big Data creates its own risks")
    st.write(
        "A good model is not the end of risk management. It is a new risk to manage.")

    r1c, r2c, r3c, r4c = st.columns(4)
    r1c.markdown(
        """
<div class="risk-card"><h4>📉 Model risk and drift</h4>
<p>Patterns change and fraudsters adapt. A model that worked yesterday can fail today.</p>
<div class="control">Control: monitor, set alerts, retrain.</div></div>
""",
        unsafe_allow_html=True,
    )
    r2c.markdown(
        """
<div class="risk-card"><h4>🧪 Data quality</h4>
<p>This is veracity. Errors in the data become confident errors in decisions.</p>
<div class="control">Control: validation checks on every input file.</div></div>
""",
        unsafe_allow_html=True,
    )
    r3c.markdown(
        """
<div class="risk-card"><h4>🔐 Cybersecurity</h4>
<p>Large files of personal and financial data are attractive targets for attackers.</p>
<div class="control">Control: anonymisation, access control, privacy by design.</div></div>
""",
        unsafe_allow_html=True,
    )
    r4c.markdown(
        """
<div class="risk-card"><h4>⚖️ Ethics and fairness</h4>
<p>Who gains and who is harmed? A model can be accurate on average and unfair to a group.</p>
<div class="control">Control: subgroup analysis and human review.</div></div>
""",
        unsafe_allow_html=True,
    )

    st.divider()

    st.markdown("#### Drift check: do validation and test scores look alike?")
    psi = population_stability_index(val_p, test_p)
    if psi < 0.10:
        psi_state, psi_msg = "Stable", "No meaningful shift between the two score distributions."
    elif psi < 0.25:
        psi_state, psi_msg = "Moderate shift", "Investigate before trusting the model."
    else:
        psi_state, psi_msg = "Significant shift", "Retrain or recalibrate the model."

    p1c, p2c = st.columns([1, 2])
    with p1c:
        st.metric("Population Stability Index",
                  f"{psi:.4f}", delta=psi_state, delta_color="off")
        st.caption(
            "Common rule of thumb: below 0.10 stable, 0.10 to 0.25 moderate, above 0.25 significant.")
    with p2c:
        bins_d = np.linspace(0, 1, 26)
        centers_d = (bins_d[:-1] + bins_d[1:]) / 2
        fig_psi = go.Figure()
        fig_psi.add_trace(go.Scatter(
            x=centers_d, y=np.histogram(val_p, bins_d)[0] / len(val_p), name="Validation",
            line=dict(color=BLUE, width=3)))
        fig_psi.add_trace(go.Scatter(
            x=centers_d, y=np.histogram(test_p, bins_d)[0] / len(test_p), name="Test",
            line=dict(color=AMBER, width=3, dash="dash")))
        fig_psi.update_layout(xaxis_title="Predicted fraud probability", yaxis_title="Share of transactions",
                              yaxis_type="log")
        show(fig_psi, height=300)
    reading(
        f"{psi_msg} Both sets come from the same two days, so a low value is expected here. In production, "
        "the same check would compare today's scores with the scores of the training period, every week."
    )

    st.divider()

    st.markdown("#### Who is affected? Performance by transaction amount")
    seg_df = test_df.copy()
    seg_df["flagged"] = seg_df["probability"] >= DEFAULT_THRESHOLD
    try:
        seg_df["band"] = pd.qcut(seg_df["amount"], 4, duplicates="drop")
        seg_df["Amount band"] = seg_df["band"].astype(str)
        rows = []
        for band, g in seg_df.groupby("band", observed=True):
            frauds = int((g["actual"] == 1).sum())
            caught = int(((g["actual"] == 1) & g["flagged"]).sum())
            false_alarms = int(((g["actual"] == 0) & g["flagged"]).sum())
            rows.append({
                "Amount band": str(band),
                "Transactions": len(g),
                "Frauds": frauds,
                "Frauds caught": caught,
                "Recall": caught / frauds if frauds else np.nan,
                "False alarms": false_alarms,
                "False-alarm rate": false_alarms / max(int((g["actual"] == 0).sum()), 1),
            })
        seg = pd.DataFrame(rows)

        sg1, sg2 = st.columns([1.2, 1])
        with sg1:
            fig_seg = go.Figure(go.Bar(
                x=seg["Amount band"], y=seg["Recall"], marker_color=GREEN,
                text=[f"{v:.0%}" if pd.notna(
                    v) else "n/a" for v in seg["Recall"]],
                textposition="outside"))
            fig_seg.update_layout(title="Fraud recall by amount quartile",
                                  xaxis_title="Transaction amount band", yaxis_title="Recall",
                                  yaxis_tickformat=".0%", yaxis_range=[0, 1.1])
            show(fig_seg, height=340)
        with sg2:
            display = seg.copy()
            display["Recall"] = display["Recall"].map(
                lambda v: f"{v:.1%}" if pd.notna(v) else "n/a")
            display["False-alarm rate"] = display["False-alarm rate"].map(
                lambda v: f"{v:.3%}")
            display["Transactions"] = display["Transactions"].map(
                "{:,}".format)
            st.dataframe(display, hide_index=True, use_container_width=True)
        reading(
            "An average hides differences between groups. Check that the model does not protect some "
            "transaction types much better than others. Fraud counts per band are small, so read the recall "
            "with caution."
        )
    except Exception:
        st.caption("Segment analysis unavailable for this dataset.")

    st.markdown("#### Monitoring checklist for a real deployment")
    st.write(
        """
        - Track recall, precision and PR-AUC every week on recent, labelled cases.
        - Track the score distribution (PSI) against the training period.
        - Keep human review for transactions close to the threshold.
        - Re-estimate the best threshold whenever the cost of a false alarm changes.
        - Validate the model independently, as supervisors expect for model risk.
        """
    )

# ==================================================
# 8. FOOTER
# ==================================================

st.divider()
st.markdown(
    """
<div style="text-align:center; color:#8A94A6; font-size:0.82rem;">
    Fraud Risk & Analytics | Big Data and Risk Management<br>
    Predictive analytics, cost-sensitive decisions and expected loss
</div>
""",
    unsafe_allow_html=True,
)
