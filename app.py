#   .\venv\Scripts\Activate.ps1 this is for activate venv
import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="GATE Score & Study-Gap Finder",
    page_icon="🎯",
    layout="wide",
)

# 1. Load trained models safely
REG_PATH = "gate_marks_regressor.joblib"
CLF_PATH = "gate_gap_classifier.joblib"

if not (os.path.exists(REG_PATH) and os.path.exists(CLF_PATH)):
    st.error(
        "Model files (`gate_marks_regressor.joblib` aur `gate_gap_classifier.joblib`) nahi mili! "
        "Pehle `train_gate_gap.py` run karke models save karein."
    )
    st.stop()


@st.cache_resource
def load_models():
    reg = joblib.load(REG_PATH)
    clf = joblib.load(CLF_PATH)
    return reg, clf


reg_model, clf_model = load_models()

BRANCH_SUBJECTS = {
    "CS": {
        "Engineering Mathematics & Aptitude": 28,
        "Data Structures & Algorithms": 15,
        "Operating Systems": 10,
        "Database Management Systems": 9,
        "Computer Networks": 9,
        "Theory of Computation & Compiler Design": 12,
        "Computer Organization & Digital Logic": 17,
    },
    "DA": {
        "General Aptitude & Calculus/Linear Algebra": 27,
        "Probability & Statistics": 15,
        "Programming, Data Structures & Algorithms": 16,
        "Database Management & Warehousing": 10,
        "Machine Learning": 18,
        "Artificial Intelligence": 14,
    },
    "EC": {
        "Engineering Mathematics & Aptitude": 28,
        "Network Theory & Signals/Systems": 18,
        "Electronic Devices & Analog Circuits": 18,
        "Digital Circuits": 10,
        "Control Systems": 10,
        "Communications & Electromagnetics": 16,
    },
    "EE": {
        "Engineering Mathematics & Aptitude": 28,
        "Electric Circuits & Electromagnetic Fields": 15,
        "Electrical Machines": 15,
        "Power Systems": 15,
        "Control Systems & Measurements": 14,
        "Power Electronics & Analog/Digital": 13,
    },
    "ME": {
        "Engineering Mathematics & Aptitude": 28,
        "Thermodynamics & Heat Transfer": 18,
        "Fluid Mechanics & Turbomachinery": 14,
        "Strength of Materials & Theory of Machines": 18,
        "Manufacturing Engineering": 14,
        "Industrial Engineering": 8,
    },
}

ACTION_MAP = {
    "Delayed Revision": "Short notes aur formula sheet revise karein; revision gap 5 din se kam rakhein.",
    "Low PYQ Coverage": "Pichle 10-15 saal ke GATE PYQs topic-wise solve karein.",
    "Low Topic Accuracy": "Error log banayein aur galat hue concepts dobara padhein.",
    "Incomplete Syllabus": "High-weightage topics pehle complete karein.",
    "High Negative Marking": "Guesswork kam karein aur sure questions par focus karein.",
}

FEATURE_COLS = [
    "gate_branch",
    "subject",
    "gate_weightage_marks",
    "syllabus_completion",
    "pyq_solved_pct",
    "practice_hours_week",
    "days_since_revision",
    "subject_tests_taken",
    "mock_score_prev",
    "mock_score_avg",
    "topic_accuracy",
    "negative_marking_loss",
]


def detect_weak_factor(row: dict) -> str:
    scores = {
        "Delayed Revision": row["days_since_revision"] / 30.0,
        "Low PYQ Coverage": (100.0 - row["pyq_solved_pct"]) / 90.0,
        "Low Topic Accuracy": (100.0 - row["topic_accuracy"]) / 82.0,
        "Incomplete Syllabus": (100.0 - row["syllabus_completion"]) / 70.0,
        "High Negative Marking": row["negative_marking_loss"] / 4.0,
    }
    return max(scores, key=scores.get)


def get_default_values(idx: int, preset_mode: str):
    if preset_mode == "Sample Realistic Student":
        presets = [
            (85.0, 75.0, 74.0, 76.0, 7.5, 4, 6, 0.9),
            (78.0, 52.0, 62.0, 63.0, 6.0, 9, 5, 1.4),
            (72.0, 45.0, 54.0, 55.0, 4.0, 15, 3, 1.7),
            (88.0, 80.0, 78.0, 80.0, 5.0, 3, 5, 0.7),
            (65.0, 40.0, 48.0, 50.0, 3.5, 18, 2, 2.1),
            (55.0, 35.0, 42.0, 46.0, 3.0, 20, 2, 2.4),
            (70.0, 50.0, 58.0, 59.0, 5.0, 11, 4, 1.5),
        ]
        return presets[idx % len(presets)]
    return (65.0, 50.0, 58.0, 56.0, 5.0, 10, 3, 1.2)


# Sidebar Controls
with st.sidebar:
    st.header("Configuration")
    branch = st.selectbox("GATE Branch chunein", list(BRANCH_SUBJECTS.keys()))
    preset_mode = st.radio(
        "Input Preset Mode",
        ["Sample Realistic Student", "Custom Blank Values"],
        help="Demo ke liye 'Sample Realistic Student' use karein ya apne custom values dalein.",
    )
    st.divider()
    st.markdown("**Model Info:**")
    st.caption("• Regressor: HistGradientBoostingRegressor")
    st.caption("• Classifier: HistGradientBoostingClassifier")

st.title("🎯 GATE Exam Score & Study-Gap Finder")
st.markdown(
    "Apni **GATE branch** aur har subject ke preparation metrics ke basis par "
    "**expected marks**, **study-gap risk**, aur **priority revision plan** dekhein."
)

subjects_dict = BRANCH_SUBJECTS[branch]
st.subheader(f"📚 {branch} Branch — Subject Preparation Inputs")

records = []
for idx, (subj, weight) in enumerate(subjects_dict.items()):
    d_syl, d_pyq, d_mp, d_acc, d_hrs, d_rev, d_tst, d_neg = get_default_values(idx, preset_mode)
    with st.expander(f"{subj}  •  Weightage: {weight} Marks", expanded=(idx < 2)):
        c1, c2, c3, c4 = st.columns(4)
        syl = c1.slider("Syllabus Completion (%)", 0.0, 100.0, d_syl, 1.0, key=f"syl_{branch}_{preset_mode}_{subj}")
        pyq = c2.slider("PYQs Solved (%)", 0.0, 100.0, d_pyq, 1.0, key=f"pyq_{branch}_{preset_mode}_{subj}")
        mock_prev = c3.slider("Prev Mock Score (%)", 0.0, 100.0, d_mp, 1.0, key=f"mp_{branch}_{preset_mode}_{subj}")
        acc = c4.slider("Topic Accuracy (%)", 0.0, 100.0, d_acc, 1.0, key=f"acc_{branch}_{preset_mode}_{subj}")

        c5, c6, c7, c8 = st.columns(4)
        hrs = c5.number_input("Practice Hrs / Week", 0.0, 60.0, d_hrs, 0.5, key=f"hrs_{branch}_{preset_mode}_{subj}")
        rev_days = c6.number_input("Days Since Revision", 0, 365, d_rev, 1, key=f"rev_{branch}_{preset_mode}_{subj}")
        tests = c7.number_input("Subject Tests Taken", 0, 100, d_tst, 1, key=f"tst_{branch}_{preset_mode}_{subj}")
        neg_loss = c8.number_input("Neg. Marking Loss", 0.0, 15.0, d_neg, 0.1, key=f"neg_{branch}_{preset_mode}_{subj}")

        records.append({
            "gate_branch": branch,
            "subject": subj,
            "gate_weightage_marks": weight,
            "syllabus_completion": syl,
            "pyq_solved_pct": pyq,
            "practice_hours_week": hrs,
            "days_since_revision": rev_days,
            "subject_tests_taken": tests,
            "mock_score_prev": mock_prev,
            "mock_score_avg": round((mock_prev + acc) / 2.0, 1),
            "topic_accuracy": acc,
            "negative_marking_loss": neg_loss,
        })

if st.button("🚀 Analyze GATE Score & Study Gaps", type="primary", use_container_width=True):
    df_in = pd.DataFrame(records)
    raw_preds = reg_model.predict(df_in[FEATURE_COLS])

    df_in["Predicted Marks"] = [
        float(np.clip(np.round(p, 2), 0.0, float(w)))
        for p, w in zip(raw_preds, df_in["gate_weightage_marks"])
    ]
    df_in["Gap Risk"] = clf_model.predict(df_in[FEATURE_COLS])
    df_in["Weak Factor"] = [detect_weak_factor(r) for _, r in df_in.iterrows()]
    df_in["Recommended Action"] = df_in["Weak Factor"].map(ACTION_MAP)

    prio_map = {"High": 0, "Medium": 1, "Low": 2}
    df_in["_prio"] = df_in["Gap Risk"].map(prio_map)
    df_sorted = (
        df_in.sort_values(by=["_prio", "gate_weightage_marks"], ascending=[True, False])
        .drop(columns=["_prio"])
        .reset_index(drop=True)
    )

    total_score = round(float(df_sorted["Predicted Marks"].sum()), 2)
    high_cnt = int((df_sorted["Gap Risk"] == "High").sum())
    med_cnt = int((df_sorted["Gap Risk"] == "Medium").sum())
    low_cnt = int((df_sorted["Gap Risk"] == "Low").sum())

    st.divider()
    st.subheader("📊 Overall GATE Readiness Summary")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Expected GATE Score", f"{total_score} / 100")
    m2.metric("🔴 High Risk Subjects", high_cnt)
    m3.metric("🟡 Medium Risk Subjects", med_cnt)
    m4.metric("🟢 Low Risk Subjects", low_cnt)

    # Bar chart: Expected Marks vs Weightage
    st.subheader("📈 Subject-Wise Expected Marks vs. GATE Weightage")
    chart_df = df_sorted[["subject", "Predicted Marks", "gate_weightage_marks"]].rename(
        columns={"subject": "Subject", "gate_weightage_marks": "Max Weightage"}
    ).set_index("Subject")
    st.bar_chart(chart_df)

    # Priority Action Table
    st.subheader("🛠️ Priority Study-Gap Action Plan (High Risk First)")
    table_cols = [
        "subject",
        "gate_weightage_marks",
        "Predicted Marks",
        "Gap Risk",
        "Weak Factor",
        "Recommended Action",
    ]
    display_df = df_sorted[table_cols].rename(
        columns={
            "subject": "Subject",
            "gate_weightage_marks": "Weightage",
        }
    )
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    # Detailed Progress Bars
    st.subheader("📌 Subject Breakdown")
    for _, r in df_sorted.iterrows():
        ratio = min(1.0, max(0.0, float(r["Predicted Marks"]) / float(r["gate_weightage_marks"])))
        badge = "🔴 High" if r["Gap Risk"] == "High" else ("🟡 Medium" if r["Gap Risk"] == "Medium" else "🟢 Low")
        st.markdown(
            f"**{r['subject']}** — `{r['Predicted Marks']} / {r['gate_weightage_marks']}` marks  |  Risk: **{badge}**"
        )
        st.progress(ratio)
        st.caption(f"Primary Weak Factor: **{r['Weak Factor']}** → {r['Recommended Action']}")

    # CSV Report Export
    csv_bytes = display_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Study-Gap Report (CSV)",
        data=csv_bytes,
        file_name=f"gate_{branch.lower()}_study_gap_report.csv",
        mime="text/csv",
    )