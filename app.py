import streamlit as st
import requests
import pandas as pd

# --------------------------------------------------------------------------
# Page configuration
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Lendwise — Credit Card Scoring",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def extract_error(resp):
    """Turn a FastAPI error response into a readable message."""
    try:
        detail = resp.json().get("detail")
    except Exception:
        return resp.text
    if isinstance(detail, list):  # 422 validation errors
        parts = []
        for item in detail:
            loc = ".".join(str(p) for p in item.get("loc", [])[1:])
            parts.append(f"{loc}: {item.get('msg')}")
        return "; ".join(parts)
    return str(detail)


# --------------------------------------------------------------------------
# Custom styling
# --------------------------------------------------------------------------
def inject_css():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@600;700&family=Inter:wght@400;500;600&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', sans-serif;
        }
        h1, h2, h3, h4, .brand-mark, [data-testid="stMetricValue"] {
            font-family: 'Space Grotesk', sans-serif;
        }

        #MainMenu { visibility: hidden; }
        footer { visibility: hidden; }
        header[data-testid="stHeader"] { background: transparent; }

        .block-container {
            padding-top: 2.5rem;
            padding-bottom: 3rem;
            max-width: 1080px;
        }

        /* ---------- Sidebar ---------- */
        section[data-testid="stSidebar"] {
            background-color: #11201B;
            border-right: 1px solid rgba(255,255,255,0.06);
        }
        .brand-mark {
            display: flex;
            align-items: center;
            gap: 10px;
            font-size: 1.15rem;
            font-weight: 700;
            color: #EAF3EE;
            margin-bottom: 6px;
        }
        .brand-mark span.dot {
            display: inline-block;
            width: 10px;
            height: 10px;
            border-radius: 3px;
            background: linear-gradient(135deg, #3DDC97, #1FA565);
        }
        .sidebar-sub {
            color: #8FA89D;
            font-size: 0.85rem;
            line-height: 1.5;
            margin-bottom: 1.1rem;
        }
        section[data-testid="stSidebar"] .stButton > button {
            background: transparent;
            border: 1px solid rgba(61,220,151,0.45);
            color: #3DDC97;
            box-shadow: none;
            width: 100%;
        }
        section[data-testid="stSidebar"] .stButton > button:hover {
            background: rgba(61,220,151,0.08);
            transform: none;
            box-shadow: none;
            color: #3DDC97;
        }

        /* ---------- Header ---------- */
        .app-title {
            font-size: 2.15rem;
            font-weight: 700;
            color: #EAF3EE;
            margin-bottom: 0.2rem;
        }
        .app-subtitle {
            color: #8FA89D;
            font-size: 1.02rem;
            margin-bottom: 1.6rem;
        }

        /* ---------- Tabs ---------- */
        [data-baseweb="tab-list"] {
            gap: 28px;
            border-bottom: 1px solid rgba(255,255,255,0.08);
        }
        [data-baseweb="tab"] {
            background: transparent;
            padding: 8px 2px;
            font-weight: 500;
            color: #8FA89D;
        }
        [aria-selected="true"][data-baseweb="tab"] {
            color: #EAF3EE !important;
            border-bottom: 2px solid #2EC27E !important;
        }

        /* ---------- Expander ---------- */
        details {
            background-color: #11201B;
            border: 1px solid rgba(255,255,255,0.06);
            border-left: 3px solid rgba(46,194,126,0.55);
            border-radius: 10px;
            margin-bottom: 14px;
        }
        summary {
            font-weight: 600;
            font-size: 0.98rem;
            color: #E3EFE8;
            padding: 4px 2px;
        }

        /* ---------- Inputs ---------- */
        .stNumberInput label, .stSlider label {
            color: #A6BDB2;
            font-size: 0.86rem;
            font-weight: 500;
        }
        .stNumberInput input {
            background-color: #0C1814;
            border: 1px solid rgba(255,255,255,0.10);
            border-radius: 8px;
            color: #EAF3EE;
        }
        .stNumberInput input:focus {
            border-color: #2EC27E;
            box-shadow: 0 0 0 1px #2EC27E;
        }

        /* ---------- Primary button ---------- */
        .stFormSubmitButton > button {
            width: 100%;
            border: none;
            border-radius: 10px;
            padding: 0.65rem 1rem;
            font-weight: 600;
            font-size: 0.98rem;
            color: #04130C;
            background: linear-gradient(135deg, #3DDC97, #1FA565);
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }
        .stFormSubmitButton > button:hover {
            transform: translateY(-1px);
            box-shadow: 0 8px 20px rgba(46,194,126,0.28);
            color: #04130C;
        }
        .stFormSubmitButton > button:active {
            transform: translateY(0px);
        }

        /* ---------- Verdict panel ---------- */
        .verdict {
            border-radius: 10px;
            padding: 1.3rem 1.6rem;
            border-left: 4px solid;
            animation: rise 0.35s ease;
        }
        .verdict.low { border-left-color: #3DDC97; background: rgba(61,220,151,0.08); }
        .verdict.high { border-left-color: #F0616D; background: rgba(240,97,109,0.09); }
        .verdict-label {
            font-family: 'Space Grotesk', sans-serif;
            font-weight: 700;
            font-size: 1.3rem;
            color: #EAF3EE;
        }
        .verdict p {
            margin: 4px 0 0 0;
            color: #A6BDB2;
            font-size: 0.92rem;
        }
        .hero-label {
            color: #8FA89D;
            font-size: 0.86rem;
            margin: 1.2rem 0 2px 0;
        }
        .hero-value {
            font-family: 'Space Grotesk', sans-serif;
            font-weight: 700;
            font-size: 2.7rem;
            line-height: 1.1;
            color: #EAF3EE;
        }
        @keyframes rise {
            from { opacity: 0; transform: translateY(6px); }
            to { opacity: 1; transform: translateY(0); }
        }

        /* ---------- Risk meter with threshold marker ---------- */
        .meter { margin-top: 0.9rem; }
        .meter-track {
            position: relative;
            width: 100%;
            height: 10px;
            background: rgba(255,255,255,0.07);
            border-radius: 6px;
        }
        .meter-fill {
            height: 100%;
            border-radius: 6px;
            transition: width 0.5s ease;
        }
        .meter-threshold {
            position: absolute;
            top: -5px;
            width: 2px;
            height: 20px;
            background: #EAF3EE;
            border-radius: 1px;
        }
        .meter-foot {
            display: flex;
            justify-content: space-between;
            font-size: 0.78rem;
            color: #6A8277;
            margin-top: 6px;
        }

        /* ---------- Details card ---------- */
        .detail-card {
            background: #11201B;
            border: 1px solid rgba(255,255,255,0.06);
            border-radius: 10px;
            padding: 1rem 1.2rem;
            height: 100%;
        }
        .detail-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-size: 0.9rem;
            color: #C4D6CC;
            padding: 6px 0;
            border-bottom: 1px solid rgba(255,255,255,0.05);
        }
        .detail-row:last-child { border-bottom: none; }

        /* ---------- Footer ---------- */
        .app-footer {
            margin-top: 3rem;
            padding-top: 1.2rem;
            border-top: 1px solid rgba(255,255,255,0.08);
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 8px;
            font-size: 0.82rem;
            color: #6A8277;
        }
        .app-footer .footer-brand {
            font-family: 'Space Grotesk', sans-serif;
            font-weight: 600;
            color: #A6BDB2;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


inject_css()


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        '<div class="brand-mark"><span class="dot"></span>Lendwise</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="sidebar-sub">Estimates the probability that an applicant will '
        "seriously default within two years, using a tuned XGBoost model.</p>",
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown("**Backend connection**")
    base_url = st.text_input(
        "Backend base URL",
        value="https://credit-card-scoring-api.onrender.com",
        label_visibility="collapsed",
    )
    st.caption("Should point at your running FastAPI app (no trailing slash).")

    if st.button("Test connection"):
        try:
            health_resp = requests.get(f"{base_url}/health", timeout=90)
            health = health_resp.json()
            if health_resp.status_code == 200 and health.get("model_loaded"):
                st.success("Backend is up and the model is loaded.")
            else:
                st.warning("Backend is up, but the model or scaler is not loaded.")
        except requests.exceptions.RequestException:
            st.error("Backend is not reachable.")
        except ValueError:
            st.error("Unexpected response from /health.")

    st.markdown("---")
    st.caption("For educational use only — not financial or lending advice.")

predict_url = f"{base_url}/predict"


# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------
st.markdown('<div class="app-title">Credit Card Scoring</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="app-subtitle">Enter an applicant\'s financial profile to estimate their loan default risk.</div>',
    unsafe_allow_html=True,
)

tab_score, tab_about = st.tabs(["Score applicant", "About the model"])


# --------------------------------------------------------------------------
# Tab 1 — Score applicant
# --------------------------------------------------------------------------
with tab_score:
    with st.form("credit_form"):
        with st.expander("Applicant profile", expanded=True):
            c1, c2, c3 = st.columns(3)
            with c1:
                age = st.number_input(
                    "Age", min_value=18, max_value=120, value=35, step=1,
                    help="Applicant age in years",
                )
            with c2:
                monthly_income = st.number_input(
                    "Monthly income (USD)", min_value=0.0, max_value=100000.0,
                    value=5000.0, step=100.0, format="%.2f",
                    help="Gross monthly income. The model caps values above 12,645.50.",
                )
            with c3:
                dependents = st.number_input(
                    "Dependents", min_value=0, max_value=10, value=0, step=1,
                    help="Number of dependents excluding the applicant",
                )

        with st.expander("Credit & debt", expanded=True):
            c1, c2 = st.columns(2)
            with c1:
                revolving_utilization = st.number_input(
                    "Revolving utilization", min_value=0.0, max_value=2.0,
                    value=0.25, step=0.01, format="%.2f",
                    help="Credit balance divided by total credit limit. Capped at 2.0.",
                )
            with c2:
                debt_ratio = st.number_input(
                    "Debt ratio", min_value=0.0, max_value=1.5,
                    value=0.30, step=0.01, format="%.2f",
                    help="Monthly debt payments divided by gross monthly income. Capped at 1.5.",
                )
            c3, c4 = st.columns(2)
            with c3:
                open_credit_lines = st.number_input(
                    "Open credit lines and loans", min_value=0, max_value=60,
                    value=6, step=1,
                    help="Number of open credit lines and installment loans",
                )
            with c4:
                real_estate_loans = st.number_input(
                    "Real estate loans", min_value=0, max_value=10,
                    value=1, step=1,
                    help="Number of mortgage or real estate loans and lines. Capped at 10.",
                )

        with st.expander("Payment history (last 2 years)", expanded=True):
            c1, c2, c3 = st.columns(3)
            with c1:
                past_due_30_59 = st.number_input(
                    "30–59 days past due", min_value=0, max_value=10,
                    value=0, step=1, help="Times 30–59 days past due. Capped at 10.",
                )
            with c2:
                past_due_60_89 = st.number_input(
                    "60–89 days past due", min_value=0, max_value=10,
                    value=0, step=1, help="Times 60–89 days past due. Capped at 10.",
                )
            with c3:
                past_due_90 = st.number_input(
                    "90+ days late", min_value=0, max_value=10,
                    value=0, step=1, help="Times 90 or more days late. Capped at 10.",
                )

        with st.expander("Advanced settings", expanded=False):
            threshold = st.slider(
                "Decision threshold", min_value=0.05, max_value=0.95,
                value=0.50, step=0.01,
                help="Applicants whose default probability is at or above this value are classed as High Risk.",
            )

        st.caption("Tip: after typing a value, press Enter or Tab before clicking Score — otherwise the last edited field may not register.")
        submitted = st.form_submit_button("Score applicant")

    if submitted:
        payload = {
            "revolving_utilization": float(revolving_utilization),
            "age": int(age),
            "monthly_income": float(monthly_income),
            "debt_ratio": float(debt_ratio),
            "open_credit_lines": int(open_credit_lines),
            "real_estate_loans": int(real_estate_loans),
            "dependents": int(dependents),
            "past_due_30_59": int(past_due_30_59),
            "past_due_60_89": int(past_due_60_89),
            "past_due_90": int(past_due_90),
        }

        with st.expander("Request sent to the API", expanded=False):
            st.write(f"POST `{predict_url}?threshold={threshold:.2f}`")
            st.json(payload)

        response = None
        with st.spinner("Scoring applicant..."):
            try:
                response = requests.post(
                    predict_url,
                    params={"threshold": float(threshold)},
                    json=payload,
                    timeout=15,
                )
                response.raise_for_status()
                result = response.json()

                is_high = result.get("predicted_class") == 1
                risk_label = result.get("risk_label", "Unknown")
                default_prob = float(result.get("default_probability", 0.0))
                repay_prob = float(result.get("repayment_probability", 0.0))
                thr_used = float(result.get("threshold_used", threshold))
                engineered = result.get("engineered_features", {})

                default_pct = default_prob * 100
                thr_pct = thr_used * 100
                tone = "high" if is_high else "low"
                bar_color = "#F0616D" if is_high else "#3DDC97"
                note = (
                    "The model flags a high likelihood of serious delinquency within 2 years."
                    if is_high
                    else "The model expects this applicant to repay."
                )

                st.markdown("<br>", unsafe_allow_html=True)
                res_col1, res_col2 = st.columns([1.4, 1])

                with res_col1:
                    st.markdown(
                        f"""
                        <div class="verdict {tone}">
                            <div class="verdict-label">{risk_label}</div>
                            <p>{note}</p>
                            <div class="hero-label">Default probability</div>
                            <div class="hero-value">{default_pct:.1f}%</div>
                            <div class="meter">
                                <div class="meter-track">
                                    <div class="meter-fill" style="width:{default_pct}%; background:{bar_color};"></div>
                                    <div class="meter-threshold" style="left:{thr_pct}%;"></div>
                                </div>
                                <div class="meter-foot"><span>0%</span><span>Threshold {thr_pct:.0f}%</span><span>100%</span></div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                with res_col2:
                    total_late = engineered.get("TotalLate", 0)
                    retired = "Yes" if engineered.get("IsRetired") else "No"
                    balance = float(engineered.get("MonthlyBalance", 0.0))
                    st.markdown(
                        f"""
                        <div class="detail-card">
                            <div class="detail-row"><span>Repayment probability</span><span>{repay_prob * 100:.1f}%</span></div>
                            <div class="detail-row"><span>Decision threshold</span><span>{thr_pct:.0f}%</span></div>
                            <div class="detail-row"><span>Total late payments</span><span>{total_late}</span></div>
                            <div class="detail-row"><span>Retired (age over 65)</span><span>{retired}</span></div>
                            <div class="detail-row"><span>Monthly balance</span><span>${balance:,.2f}</span></div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            except requests.exceptions.ConnectionError:
                st.error(
                    f"Couldn't reach the backend at `{predict_url}`. "
                    "Make sure your FastAPI server is running."
                )
            except requests.exceptions.HTTPError:
                detail = extract_error(response) if response is not None else "no response"
                st.error(f"The server responded with an error: {detail}")
            except Exception as e:
                st.error(f"Something went wrong while scoring: {e}")


# --------------------------------------------------------------------------
# Tab 2 — About the model
# --------------------------------------------------------------------------
with tab_about:
    st.markdown("#### What this app does")
    st.write(
        "This tool sends an applicant's financial profile to a tuned XGBoost model "
        "that estimates the probability of serious delinquency (loan default) within "
        "two years. The applicant is classed as High Risk when that probability reaches "
        "the decision threshold, which defaults to 50% and can be changed under "
        "Advanced settings."
    )

    st.markdown("#### Input features")
    feature_info = pd.DataFrame(
        [
            ("revolving_utilization", "Credit balance divided by total credit limit", "0 and above, capped at 2.0"),
            ("age", "Applicant age in years", "18 – 120"),
            ("monthly_income", "Gross monthly income (USD)", "0 and above, capped at 12,645.50"),
            ("debt_ratio", "Monthly debt payments divided by monthly income", "0 and above, capped at 1.5"),
            ("open_credit_lines", "Open credit lines and installment loans", "0 and above"),
            ("real_estate_loans", "Mortgage or real estate loans and lines", "0 and above, capped at 10"),
            ("dependents", "Dependents excluding the applicant", "0 and above, capped at 10"),
            ("past_due_30_59", "Times 30–59 days past due in 2 years", "0 and above, capped at 10"),
            ("past_due_60_89", "Times 60–89 days past due in 2 years", "0 and above, capped at 10"),
            ("past_due_90", "Times 90 or more days late", "0 and above, capped at 10"),
        ],
        columns=["Field", "Description", "How the model treats it"],
    )
    st.dataframe(feature_info, hide_index=True, use_container_width=True)

    st.markdown("#### Features the backend calculates")
    engineered_info = pd.DataFrame(
        [
            ("TotalLate", "Sum of the three past-due counts"),
            ("IsRetired", "1 when the applicant is older than 65, otherwise 0"),
            ("MonthlyBalance", "Monthly income minus monthly debt payments"),
        ],
        columns=["Feature", "How it is calculated"],
    )
    st.dataframe(engineered_info, hide_index=True, use_container_width=True)

    st.markdown("#### A note on use")
    st.caption(
        "This app is for educational purposes only and does not provide financial or "
        "lending advice. Real credit decisions depend on many factors beyond what "
        "this model considers."
    )


# --------------------------------------------------------------------------
# Footer
# --------------------------------------------------------------------------
st.markdown(
    """
    <div class="app-footer">
        <span class="footer-brand">Credit Card Scoring Model</span>
        <span>
            Built by <a href="https://github.com/RafayTheAIEngineer/codealpha_task_1" target="_blank" style="color: inherit; text-decoration: underline;">Abdul Rafay</a>
            · CodeAlpha Internship Project by Abdul Rafay — Educational demo only, not financial or lending advice
        </span>
    </div>
    """,
    unsafe_allow_html=True,
)
