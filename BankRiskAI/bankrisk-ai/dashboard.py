import os, json
from pathlib import Path
import pandas as pd
import streamlit as st
from decision import compare

st.set_page_config(page_title="BankRisk AI", layout="wide")
root = Path(os.getenv("RUN", "run"))


def read(name):
    return pd.read_csv(root / (name + ".csv"))


meta = json.loads((root / "config.json").read_text())
st.caption("BANKRISK AI   /   TAIWAN   ·   2005")
st.title("Credit review simulator")
st.caption(
    f"Selected by validation average precision  ·  {meta['winner']}   /   Nine candidate models"
)
st.info(
    f"{meta['source']} · {meta['rows']:,} accounts · Research simulation only. Exposure uses the positive latest bill in NT dollars."
)
df = read("evaluation")
st.sidebar.header("Scenario assumptions")
cap = st.sidebar.slider("Review capacity (%)", 1, 50, 10) / 100
lgd = st.sidebar.slider("Loss given event (%)", 0, 100, 45) / 100
eff = st.sidebar.slider("Loss prevented by review (%)", 0, 100, 30) / 100
cost = st.sidebar.number_input("Cost per review", 0, 100000, 100)
rows, _ = compare(df, cap, lgd, eff, cost)
a, b, c = st.columns(3)
a.metric("Held-out accounts", f"{len(df):,}")
b.metric("Available reviews", int(rows.reviews.iloc[0]))
c.metric("Observed event rate", f"{df.target.mean():.1%}")
q, m, g, h = st.tabs(
    ["Review policies", "Model performance", "Group audit & stress", "Score an example"]
)
with q:
    row = rows.iloc[1]
    st.subheader(
        f"{meta['winner']} identifies {row.events:.0f} of {df.target.sum():,} defaults"
    )
    st.write(
        f"Precision {row.precision:.1%} · Recall {row.recall:.1%} · Lift {row.precision/df.target.mean():.2f}× over the test event rate"
    )
    if (root / "capacity.csv").exists():
        curves = read("capacity")
        st.caption("Recall across review capacities (%)")
        st.line_chart(
            curves[
                curves.model.isin([meta["winner"], "Logistic", "Hybrid", "Stack"])
            ].pivot(index="capacity", columns="model", values="recall")
        )
    st.subheader("Simulated net benefit relative to no review")
    st.caption(
        "Selected risk uses probability alone. Selected loss multiplies that probability by the latest positive bill. Expected loss applies the same calculation to the hybrid."
    )
    st.bar_chart(
        rows.set_index("policy").simulated_net, horizontal=True, color="#167869"
    )
    st.dataframe(rows.round(4), hide_index=True)
    st.caption(
        "Hybrid + uncertainty ranks by exposure × (risk + dropout standard deviation). Retained Brier measures hybrid probability error on unreviewed cases. Smaller is better. The reviewed groups vary by policy."
    )
    st.download_button("Export scenario", rows.to_csv(index=False), "scenario.csv")
with m:
    table = read("metrics")
    st.subheader("Validation ranking before calibration")
    st.dataframe(read("validation").round(5), hide_index=True)
    st.subheader("Repeat test benchmark")
    st.dataframe(table.round(5), hide_index=True)
    st.caption("95% bootstrap intervals at the original 10% capacity")
    st.dataframe(read("intervals").round(4), hide_index=True)
    model = st.selectbox(
        "Calibration by probability bin",
        table.model.unique(),
        index=list(table.model.unique()).index(meta["winner"]),
    )
    bins = read("calibration")
    st.line_chart(
        bins[(bins.model == model) & (bins.stage == "calibrated")][
            ["predicted", "observed"]
        ].reset_index(drop=True)
    )
    if (root / "xgb_shap.csv").exists():
        st.subheader("XGBoost • strongest contributions")
        st.bar_chart(
            read("xgb_shap").head(10).set_index("feature"),
            horizontal=True,
            color="#167869",
        )
    st.subheader("LightGBM • mean absolute SHAP value")
    st.bar_chart(read("shap").set_index("feature"), horizontal=True)
with g:
    st.caption(
        "Fixed evaluation reports. Audit uses 10% capacity with the validation-selected probability ranking. Stress scenarios use fixed odds and severity assumptions. Sidebar controls apply to review policies only."
    )
    st.dataframe(read("groups").round(4), hide_index=True)
    st.dataframe(read("stress").round(2), hide_index=True)

with h:
    st.subheader("Try a fictional six-month history")
    st.caption(
        "Use only invented examples. Status, bills and payments run oldest to newest. This historical demonstration cannot make lending decisions."
    )
    from api import Account, score

    example = st.text_area("Example JSON", Path("example.json").read_text(), height=180)
    if st.button("Calculate example"):
        try:
            result = score(Account.model_validate_json(example))
            st.metric(
                result["selected_model"] + " probability",
                f"{result['selected_probability']:.2%}",
            )
            st.json(result)
        except ValueError as err:
            st.error(str(err))
