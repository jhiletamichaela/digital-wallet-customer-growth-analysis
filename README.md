# Digital Wallet Customer Growth: Segmentation & Early Churn Prediction

An end-to-end data science portfolio project analyzing **6.35 million organic mobile money transactions** (PaySim dataset) to uncover drivers of user retention, multi-feature stickiness, and mid-month churn.

> **Presentation Deck:** View the full visual slide presentation in [`DS - Customer Growth E-Wallets.pdf`](./DS%20-%20Customer%20Growth%20E-Wallets.pdf)  
> **Full Analysis Notebook:** Explore the complete Python code and outputs in [`DS - Customer Growth [22-11-26].ipynb`](./DS%20-%20Customer%20Growth%20%5B22-11-26%5D.ipynb)

---

## 1. Business Context & Objectives
Acquiring digital wallet users is costly; sustainable growth depends on deepening feature adoption and retaining user liquidity inside the ecosystem. Using a 30-day transactional dataset, this project answers three core growth questions:
1. **Product Stickiness:** How strongly does multi-feature usage (`CASH_IN`, `PAYMENT`, `TRANSFER`, `DEBIT`) impact transaction volume and user lifespan?
2. **Customer Segmentation:** Which distinct user personas emerge from transactional behavior, and how should product and promo strategies be tailored?
3. **Early Churn Prediction:** Can first-half behavioral signals (Days 1–15) predict second-half inactivity (Days 16–30) without data leakage?

---

## 2. Dataset & Methodology
* **Data Hygiene & Entity Audit:** Filtered out `8,213` fraudulent transactions (`isFraud == 0`) to isolate **6,354,407 organic transactions**, then aggregated longitudinal activity across **569,284 active user accounts**.
* **Feature Engineering:** Engineered Recency, Frequency, Monetary (RFM), Product Diversity (`unique_tx_types`), Payday Affinity (Days 1–5 & 25–31), and Balance Drain Ratio (`newbalanceOrig == 0`).
* **Unsupervised Segmentation:** Applied `log1p` transformation and `StandardScaler` prior to **K-Means Clustering (`K=4`)**, validated via Elbow Method and Silhouette Score.
* **Leakage-Free Churn Modeling:** Split the timeline into an **Observation Window (Days 1–15)** and a **Prediction Window (Days 16–30)** to train a class-balanced **Random Forest Classifier**.

---

## 3. Key Findings & Insights

### A. Multi-Feature Adoption Drives ~3.9x Higher Spend
* Users relying on **1 transaction type** (`160,383` accounts) churn within an average lifespan of **2.5 days** (`175.1K` median spend).
* Migrating from **1 to 2 features** (`202,939` accounts) lifts median spend by **~3.9x** (`678.5K`) and extends active lifespan to **8.7 days**.
* Power users adopting **3–4 features** sustain **14.0–16.9 days** of activity (`2.63M–4.15M` median spend).
* **Balance Drain Risk:** `42.8%` of `CASH_OUT` and `42.5%` of `TRANSFER` transactions completely deplete sender balances to zero, driving a sharp drop in activity after **Day 17**.

### B. Customer Segmentation (`K-Means, K=4`)
| Segment Persona | Share (Users) | Avg Recency | Med. Freq | Med. Monetary | Avg Features | Core Behavioral Trait |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Cluster 1: Ecosystem Power Users** | **28.7%** (`163.5K`) | 10.1 days | **14x** | **3.53M** | **3.10** | Multi-feature ecosystem backbone (`16.0d` lifespan) |
| **Cluster 2: Mid-Month Drop-Offs** | **30.2%** (`172.0K`) | **14.5 days** | 5x | 774.5K | 2.20 | Largest cohort; active early, dormant after Day 15 |
| **Cluster 3: Payday-Driven Actives** | **16.6%** (`94.7K`) | **4.2 days** | 3x | 545.4K | 1.81 | Most recent users; `30.1%` activity during payday |
| **Cluster 0: One-Off / Dormant** | **24.4%** (`139.0K`) | 14.4 days | **1x** | **146.3K** | **1.09** | Single-transaction users churning within `1.9` days |

### C. Early Churn Prediction (`Random Forest`)
* Evaluated on `92,615` holdout users (`31.8%` second-half churn rate), achieving **0.6801 ROC-AUC** and **63% Recall** on churners.
* **Top Churn Drivers (Days 1–15):** First-Half Monetary Volume (`36.9%`), Balance Drain Ratio (`16.0%`), Frequency (`13.0%`), and Feature Diversity (`11.0%`).

---

## 4. Actionable Growth Recommendations
* **Mid-Month Drop-Offs (`30.2%`):** Trigger automated Day 15–18 merchant or bill cashback and reward users with loyalty points for maintaining a minimum balance or enabling automated savings.
* **Ecosystem Power Users (`28.7%`):** Reduce basic promo subsidies and cross-sell higher-margin financial products, such as credit lines (BNPL) or high-yield savings accounts.
* **Payday-Driven Actives (`16.6%`):** Launch payday cross-feature missions (Days 25–5) bundling wallet top-ups with utility bill payments to move users from `1.8` to `3+` features.
* **One-Off Users (`24.4%`):** Deploy 72-hour second-transaction incentives immediately after the first transaction and cap paid retargeting after Day 20 to preserve marketing ROI.
* **Next Step:** Run a controlled **A/B test** on Day 15 retention incentives to measure incremental transaction lift before full rollout.

---

## 5. How to Reproduce
1. Download the [PaySim1 Dataset on Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1/data) (`PS_20174392719_1491204439457_log.csv`).
2. Install required libraries:
   ```bash
   pip install pandas numpy scikit-learn matplotlib seaborn
