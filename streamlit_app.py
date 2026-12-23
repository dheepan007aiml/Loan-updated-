import random
import pandas as pd
import streamlit as st
import core

st.set_page_config(page_title="Loan Eligibility Studio", page_icon="💰", layout="wide")

@st.cache_resource
def get_art():
    return core.train("loan.csv")

art = get_art(); model = art["model"]
S = st.session_state
S.setdefault("history", [])

DEFAULTS = dict(dep=1, edu="Graduate", se="No", inc=1_200_000, loan=3_000_000, term=10, cibil=700,
                res=2_000_000, com=500_000, lux=500_000, bank=800_000)
for k, v in DEFAULTS.items():
    S.setdefault(k, v)

def randomize():
    S.update(dep=random.randint(0, 5), edu=random.choice(["Graduate", "Not Graduate"]), se=random.choice(["Yes", "No"]),
             inc=random.randrange(200_000, 9_900_000, 100_000), loan=random.randrange(300_000, 30_000_000, 100_000),
             term=random.randint(2, 20), cibil=random.randint(300, 900), res=random.randrange(0, 20_000_000, 100_000),
             com=random.randrange(0, 15_000_000, 100_000), lux=random.randrange(300_000, 20_000_000, 100_000),
             bank=random.randrange(0, 10_000_000, 100_000))

def current():
    return dict(no_of_dependents=S.dep, education=int(S.edu == "Not Graduate"), self_employed=int(S.se == "Yes"),
                income_annum=S.inc, loan_amount=S.loan, loan_term=S.term, cibil_score=S.cibil,
                residential_assets_value=S.res, commercial_assets_value=S.com,
                luxury_assets_value=S.lux, bank_asset_value=S.bank)

st.title("💰 Loan Eligibility Studio")
tab_pred, tab_whatif, tab_batch, tab_insight, tab_hist = st.tabs(
    ["🎯 Predict", "🎚️ What-if", "📂 Batch", "📊 Model insights", "🕘 History"])

with st.sidebar:
    st.header("Applicant details")
    st.button("🎲 Fill random data", on_click=randomize, use_container_width=True)
    st.number_input("Dependents", 0, 10, key="dep")
    st.selectbox("Education", ["Graduate", "Not Graduate"], key="edu")
    st.selectbox("Self-employed", ["No", "Yes"], key="se")
    st.number_input("Annual income (₹)", 0, step=100_000, key="inc")
    st.number_input("Loan amount (₹)", 0, step=100_000, key="loan")
    st.number_input("Loan term (years)", 1, 30, key="term")
    st.number_input("CIBIL score", 300, 900, key="cibil")
    st.number_input("Residential assets (₹)", 0, step=100_000, key="res")
    st.number_input("Commercial assets (₹)", 0, step=100_000, key="com")
    st.number_input("Luxury assets (₹)", 0, step=100_000, key="lux")
    st.number_input("Bank assets (₹)", 0, step=100_000, key="bank")

row = core.make_row(current())
p = core.prob(model, row)

# ---------------- Predict ----------------
with tab_pred:
    if st.button("Predict", type="primary"):
        S.history.append({**{k: v for k, v in current().items()}, "probability": round(p, 3),
                          "decision": "Approved" if p >= 0.5 else "Rejected"})
        if p >= 0.5: st.balloons()
    approved = p >= 0.5
    c1, c2, c3 = st.columns(3)
    c1.metric("Decision", "✅ Approved" if approved else "❌ Rejected")
    c2.metric("Approval probability", f"{p:.1%}")
    rate = core.interest_rate(p)
    c3.metric("Suggested interest rate", f"{rate}% p.a." if rate else "N/A")
    st.progress(min(max(p, 0.0), 1.0))

    if approved:
        e = core.emi(S.loan, rate, S.term)
        st.success(f"Estimated EMI: **₹{e:,.0f}/month** over {S.term} years ({e / (S.inc / 12) * 100:.0f}% of monthly income). "
                   "Better approval confidence = lower rate (risk-based pricing).")
    else:
        cf = core.counterfactual(model, row)
        st.subheader("How to get approved")
        if cf:
            for line in cf: st.markdown(f"- {line}")
        else:
            st.write("No single change is enough; several factors need to improve together.")
        me = core.max_eligible(model, row)
        st.info(f"Estimated maximum eligible loan with this profile: **₹{me:,.0f}**" if me > 0
                else "No loan amount is predicted eligible with this profile as is.")

    st.subheader("Why this result?")
    _, contrib = core.explain(model, row, art["medians"])
    st.caption("Change in approval probability vs. a typical applicant (positive = pushes toward approval, negative = against).")
    st.bar_chart(contrib, horizontal=True)

    flags = core.anomaly_flags(row, art["iso"])
    if flags:
        st.warning("🚩 **Fraud / consistency flags** (route to manual review)\n\n" + "\n".join(f"- {f}" for f in flags))
    else:
        st.caption("🟢 No fraud or consistency flags.")
    if p < 0.5 and 0.35 <= p:
        st.info("🧑‍💼 Borderline case: recommend human-officer review.")

# ---------------- What-if ----------------
with tab_whatif:
    st.write("Move the sliders to see approval probability change live (sidebar values are the starting point).")
    w1, w2 = st.columns(2)
    wc = w1.slider("CIBIL score", 300, 900, int(S.cibil), key="w_c")
    wl = w1.slider("Loan amount (₹)", 100_000, max(40_000_000, int(S.loan)), int(S.loan), step=100_000, key="w_l")
    wt = w2.slider("Loan term (years)", 1, 30, int(S.term), key="w_t")
    wi = w2.slider("Annual income (₹)", 100_000, max(10_000_000, int(S.inc)), int(S.inc), step=100_000, key="w_i")
    d = current(); d.update(cibil_score=wc, loan_amount=wl, loan_term=wt, income_annum=wi)
    wp = core.prob(model, core.make_row(d))
    m1, m2, m3 = st.columns(3)
    m1.metric("Approval probability", f"{wp:.1%}", f"{(wp - p) * 100:+.1f} pts vs. current")
    m2.metric("Decision", "Approved" if wp >= .5 else "Rejected")
    r = core.interest_rate(wp)
    m3.metric("EMI", f"₹{core.emi(wl, r, wt):,.0f}" if r else "N/A")
    st.subheader("EMI calculator")
    e1, e2, e3 = st.columns(3)
    ea = e1.number_input("Principal (₹)", 0, value=int(S.loan), step=100_000, key="e_a")
    er = e2.number_input("Rate (% p.a.)", 0.0, 40.0, 10.0, key="e_r")
    ey = e3.number_input("Years", 1, 30, int(S.term), key="e_y")
    emi_v = core.emi(ea, er, ey)
    st.write(f"**EMI ₹{emi_v:,.0f}/month** · total interest ₹{emi_v * ey * 12 - ea:,.0f}")

# ---------------- Batch ----------------
with tab_batch:
    st.write("Upload a CSV with the same columns as `loan.csv` (education: Graduate/Not Graduate; self_employed: Yes/No).")
    up = st.file_uploader("CSV file", type="csv")
    if up:
        try:
            res = core.batch_predict(model, pd.read_csv(up))
            st.dataframe(res, use_container_width=True)
            st.write(res["decision"].value_counts())
            st.download_button("Download results", res.to_csv(index=False), "loan_predictions.csv", "text/csv")
        except Exception as ex:
            st.error(f"Could not process file: {ex}")

# ---------------- Insights ----------------
with tab_insight:
    mt = art["metrics"]
    cols = st.columns(6)
    for c, (k, v) in zip(cols, [("Accuracy", mt["accuracy"]), ("Precision", mt["precision"]), ("Recall", mt["recall"]),
                                ("F1", mt["f1"]), ("ROC-AUC", mt["auc"]), ("5-fold CV acc.", mt["cv"])]):
        c.metric(k, f"{v:.2%}")
    st.caption("⚠️ Near-perfect scores suggest the dataset labels follow a deterministic rule (it looks synthetic). "
               "Real-world lending data would score lower; treat this as a demonstration.")
    i1, i2 = st.columns(2)
    with i1:
        st.subheader("Feature importance")
        st.bar_chart(art["importance"].rename(index=core.LABELS), horizontal=True)
    with i2:
        st.subheader("Confusion matrix (test set)")
        st.dataframe(pd.DataFrame(art["cm"], index=["Actual Rejected", "Actual Approved"],
                                  columns=["Pred. Rejected", "Pred. Approved"]))
    st.subheader("Fairness audit")
    st.caption("Approval rates across groups on the test set. Large gaps between groups with similar actual rates would indicate bias.")
    fair = art["fairness"].copy()
    fair["group"] = fair.apply(lambda r: {0: "Graduate" if r.attribute == "education" else "Not self-employed",
                                          1: "Not Graduate" if r.attribute == "education" else "Self-employed"}[r.group], axis=1)
    st.dataframe(fair, use_container_width=True)
    gap = fair.groupby("attribute")["predicted_approval"].agg(lambda s: s.max() - s.min())
    for a, g in gap.items():
        (st.success if g < 0.05 else st.warning)(f"{a}: approval-rate gap {g:.1%} " + ("(within 5% tolerance)" if g < .05 else "(review for bias)"))

# ---------------- History ----------------
with tab_hist:
    if S.history:
        h = pd.DataFrame(S.history)
        st.dataframe(h, use_container_width=True)
        st.download_button("Download audit log", h.to_csv(index=False), "decision_log.csv", "text/csv")
        if st.button("Clear history"): S.history = []; st.rerun()
    else:
        st.write("No predictions yet. Press **Predict** to log a decision.")
