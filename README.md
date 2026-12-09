# Employee Engagement, Satisfaction & Burnout Diagnostics

An early-warning people-analytics dashboard for **Palo Alto Networks** (Streamlit + Plotly + scikit-learn). It detects declining engagement and burnout risk from routine HR data so managers can act before employees resign.

> **Data note:** the app analyses the supplied 1,470-row, 31-column workforce file. Findings describe that file and are cross-sectional associations, not causal effects. Validate on live HR data before operational use.

## Features

| Tab | What it shows |
|---|---|
| Engagement Health | Organisation-wide Engagement Index, rating distributions, Stayed vs. Left comparison, attrition by engagement band, ordinal-scale validity check (Cronbach's alpha, Spearman matrix) |
| Burnout Risk | High/Medium/Low segments, overtime x work-life-balance scatter and heatmap, travel and commute workload stress, role-level risk table |
| Role & Career Stage | Engagement and attrition heatmaps by Job Role x Job Level, tenure curves, promotion-stagnation analysis |
| Manager Action Panel | Priority-ranked alert list (CSV export), rule-based recommendations, intervention playbook, reference attrition model |

Sidebar controls: CSV uploader (fallback), Department, Job Role, Overtime toggle, Engagement threshold slider, Tenure range slider.

## Indices

| Index | Definition |
|---|---|
| Engagement Index (1-4) | Mean of JobInvolvement, JobSatisfaction, EnvironmentSatisfaction, RelationshipSatisfaction |
| Burnout Risk Level | High: OverTime = Yes **and** WorkLifeBalance <= 2; Medium: either; Low: neither |
| Work-Life Balance Index | Mean WorkLifeBalance within a segment |
| Satisfaction Stability | Population SD of Job, Environment, Relationship satisfaction (lower = more consistent) |
| Workload Stress (1-6) | Travel intensity (Non-Travel 1, Rarely 2, Frequently 3) x OverTime (No 1, Yes 2) |
| Priority Score (0-100) | Triage aid: engagement deficit 40, burnout 35, workload stress 15, promotion stagnation 10 |

Burnout level is a transparent proxy rule, not a clinical measure.

## Quick start

```bash
git clone <your-repo-url>
cd <your-repo>
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# place Palo_Alto_Networks.csv next to app.py (or upload it in the sidebar)
streamlit run app.py
```

Required columns include `Attrition`, `BusinessTravel`, `Department`, `JobRole`, `JobLevel`, `OverTime`, `WorkLifeBalance`, `YearsAtCompany`, `YearsSinceLastPromotion`, `YearsInCurrentRole`, `YearsWithCurrManager`, `DistanceFromHome` and the four engagement ratings. `Attrition` may be 0/1 or Yes/No.

## Repository layout

```
.
├── app.py                  # Streamlit application
├── requirements.txt
├── README.md
└── Palo_Alto_Networks.csv  # data file (add yourself; see privacy note)
```

## Key findings (on the supplied file)

- Attrition is 16.1% (237 of 1,470).
- Overtime staff leave at 30.5% vs. 10.4% (odds ratio 3.77) and make up 53.6% of leavers.
- Attrition by burnout level: Low 9.1%, Medium 21.4%, High 33.3%.
- Attrition is 42.0% when the Engagement Index is below 2.0, versus about 11% above 3.0.
- First-year attrition is 34.9%; engagement does not decline with tenure.
- The four engagement dimensions are nearly uncorrelated (Cronbach's alpha about 0.00), so review them individually.
- Combined indices reach cross-validated AUC about 0.75: suitable for prioritising support, not for individual decisions.

## Responsible use

- Flags should trigger **supportive** actions (workload rebalancing, time off, flexible schedules, check-ins), never discipline, pay or termination decisions.
- Gender, age and marital status are not used in any index; audit flag rates across protected groups regularly.
- Restrict row-level views to authorised HR staff; suppress small groups in reports.
- Review obligations under GDPR, the EU AI Act and India's DPDP Act before deployment. Do not extend the tool to biometric or behavioural emotion inference.

## Limitations

Cross-sectional data, binary attrition without timing, proxy burnout rule, binary overtime flag, and judgmental priority weights.

## License

Choose a licence (for example MIT) and add a `LICENSE` file. Do not commit real employee data to a public repository.
