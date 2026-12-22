# 🛡️ CODShield AI

**Predict fake and refused Cash-on-Delivery orders *before* you ship them.**

In Pakistan, roughly 20–35% of COD e-commerce orders are refused at the door or returned. The seller pays courier fees both ways, and the stock is stuck in transit for days. CODShield AI scores each order at checkout and tells the seller what to do next:

| Output | Example |
|---|---|
| Calibrated return probability | `0.62`: about 62% of orders like this one come back |
| Risk band | `high` |
| Cost-optimal action | **Ship** · **Call / WhatsApp to confirm** · **Ask for advance payment** |
| Expected saving | `PKR 214` vs. shipping blindly |
| Reasons | ▲ Unverified phone · ▲ Vague address ("near masjid") · ▲ 2 AM Instagram order · ▼ Loyal customer |

[![CI](https://github.com/rabelfatima1010-cmd/codshield-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/rabelfatima1010-cmd/codshield-ai/actions) ![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-orange) ![Vercel](https://img.shields.io/badge/deploy-Vercel-black)

[![Live demo](https://img.shields.io/badge/Live%20demo-codshield--ai.vercel.app-10b981?style=for-the-badge)](https://codshield-ai.vercel.app) · **API:** `POST /api/predict`

![CODShield AI dashboard](docs/screenshot.png)

---

## Results (held-out test set, 12,000 orders)

| Model | ROC-AUC | PR-AUC | Brier ↓ | Returns caught in top-20% riskiest |
|---|---|---|---|---|
| Logistic regression (baseline) | 0.771 | 0.546 | 0.1504 | 45.3% |
| **Gradient Boosting** | **0.780** | **0.566** | **0.1474** | **46.8%** |
| Gradient Boosting + isotonic calibration (served) | 0.778 | 0.547 | 0.1480 | 46.5% |

**5-fold cross-validation ROC-AUC:** gradient boosting **0.780 ± 0.007** vs logistic regression 0.776 ± 0.009. The ranking is stable across folds, and the boosted model consistently picks up the non-linear interactions (for example late-night × social-media orders).

**Ranking power:** reviewing the riskiest **30%** of orders catches **60.6%** of all returns, against 30% for random review. ROC-AUC stays between **0.755 and 0.843 in every city**, so no region is left behind.

**Business impact:** I applied the cost-optimal policy to the test orders and compared it with shipping everything. Return-related losses fell from **PKR 1,771,200 to PKR 1,352,807**, which is **23.6% less** or **≈ PKR 34,900 saved per 1,000 orders**. That figure already subtracts confirmation-call costs and the margin lost when genuine buyers refuse to pay an advance.

> ⚠️ **About the data:** there is no public dataset of COD returns, so the model is trained on **60,000 synthetic orders**. They come from a simulator built on known Pakistani COD return patterns: city-level return rates, impulse buying, address quality, phone verification and customer history. The simulator includes a *hidden* customer trait, so first-time buyers really are harder to predict, as they are in production. The numbers above show the method works; they are not a production guarantee. A real deployment retrains on the store's own order and courier history.

---

## What makes it more than a notebook

1. **No train/serve skew.** Training (`ml/train.py`) and serving (`api/_core.py`) call the *same* `featurize()` function.
2. **Pure-Python serving.** The trained scikit-learn model is exported into plain Python data structures. The Vercel function needs **no numpy or scikit-learn**: the bundle is ~300 KB and inference takes **≈0.2 ms per order**. A parity test checks that exported predictions match scikit-learn to **< 1e-15**.
3. **Calibrated probabilities.** An isotonic calibrator is fitted on a separate calibration split and clipped to [2%, 95%], so sparse tail bins can never claim certainty. *Honest finding:* gradient boosting trained with log-loss was already well calibrated on this data, so calibration barely changed the metrics. It stays in the pipeline as a safeguard for retraining on real store data, which is usually less tidy.
4. **Decision theory instead of a fixed threshold.** Each order gets the action with the lowest **expected cost**, given the seller's own return cost, margin, call cost and customer abandonment rate:

   ```
   E[ship]    = p · R
   E[confirm] = C_call + p · (1 − catch_rate) · R
   E[advance] = p · residual · R + (1 − p) · abandon · margin · value
   ```
   Change the cost inputs and the policy adapts, with no retraining.
5. **Exact per-order explanations.** Tree-path (Saabas) attribution: internal node values are recomputed at export time, so feature contributions add up *exactly* to the model's log-odds. One-hot features are grouped into readable factors such as "Delivery city" and "Address quality".
6. **Built-in drift monitoring.** Every bulk request of 50+ orders is compared with the training distribution using the **Population Stability Index** across 9 inputs: order value, discount, hour, customer history, account age, address length, and the city, channel and category mix. The dashboard flags *stable / moderate / significant* drift and tells the seller when to retrain.
7. **Rigorous validation.** 5-fold stratified cross-validation, a separate calibration split, a held-out test set, a cumulative-gains curve, and **per-segment checks** (every city, channel and category) so the model can't look good on average while failing for one group.
8. **Production-minded API and CI.** Input validation with per-row errors, batch limits, configurable costs, CORS, and a `/api/model` model card endpoint. GitHub Actions runs the tests on Python 3.11 and 3.12, and fails the build if heavy ML libraries creep into the serving code.

## Architecture

```
Order JSON / CSV
   │
   ▼
normalize() ── validation, defaults, per-row errors
   │
   ▼
featurize() ── 39 features (shared by training and serving)
   │
   ▼
Gradient Boosting, 300 trees (pure-Python tree walk) ──► Saabas contributions ──► reasons
   │
   ▼
Isotonic calibration ──► P(return)
   │
   ▼
Expected-cost policy ──► ship / confirm / advance + PKR saving

Batch of orders ──► PSI vs training reference ──► drift alert / retrain advice
```

## Project structure

```
api/
  _core.py         feature engineering, tree inference, calibration, policy, explanations, drift (PSI)
  _model_data.py   exported model (generated by ml/train.py)
  _http.py         request validation + JSON responses
  predict.py       POST /api/predict  (Vercel Python function)
  model.py         GET  /api/model    (model card)
public/
  index.html       dashboard: single order, bulk CSV scoring, model card, API docs
  sample_orders.csv
ml/
  generate_data.py synthetic COD order simulator
  train.py         train → calibrate → evaluate → export → parity check
  model_card.json
tests/test_core.py 8 unit tests: ranking, attribution maths, validation, drift, costs
.github/workflows/ci.yml   CI on Python 3.11 + 3.12
dev_server.py      local server that mirrors the Vercel layout
```

## Run locally

```bash
pip install -r ml/requirements.txt        # only needed for training/tests
python ml/generate_data.py --rows 60000   # build the dataset
python ml/train.py                        # train + export api/_model_data.py
python -m pytest tests -q                 # 8 tests
python dev_server.py                      # http://localhost:8000
```

## Deploy to Vercel (free)

1. Push this repository to GitHub.
2. In Vercel, choose **Add New → Project → Import** the repository. Leave **Framework Preset = Other** and change nothing else (`vercel.json` already sets things up).
3. Click Deploy. The static dashboard is served from `public/`, and `api/*.py` become Python serverless functions with **no dependencies to install**.

## API

```bash
curl -X POST https://codshield-ai.vercel.app/api/predict \
  -H "Content-Type: application/json" \
  -d '{"order": {"city":"Multan","order_value":7800,"items_count":3,"category":"fashion",
       "channel":"social","customer_prior_orders":0,"customer_prior_returns":0,
       "account_age_days":1,"order_hour":1,"discount_pct":40,
       "address":"near main chowk","phone_verified":false},
       "costs": {"return_cost": 650}}'
```

Send `{"orders": [...]}` to score up to 2,000 orders per request. Every field except `order_value` has a sensible default.

| Field | Type | Notes |
|---|---|---|
| `city` | string | Karachi, Lahore, Islamabad, Rawalpindi, Faisalabad, Multan, Peshawar, Quetta, Hyderabad, Sialkot, Gujranwala; anything else becomes `Other` |
| `order_value` | number | PKR, **required** |
| `items_count` | int | |
| `category` | string | fashion, electronics, beauty, home, accessories |
| `channel` | string | website, social, whatsapp, marketplace |
| `customer_prior_orders` / `customer_prior_returns` | int | |
| `account_age_days`, `order_hour`, `discount_pct` | number | |
| `address` | string | raw text; quality is derived automatically |
| `phone_verified`, `partial_advance`, `is_weekend` | bool | |

## Roadmap (Pro / custom version)

- Retrain on the store's own orders and courier delivery outcomes, with monthly retraining and drift monitoring
- Shopify / WooCommerce webhooks plus courier APIs (TCS, Leopards, PostEx, Trax)
- Automatic WhatsApp confirmation flow for orders flagged "confirm"
- Cross-store repeat-refuser detection by phone and address fingerprint
- SHAP-based explanations and a per-store tuned cost policy

## Tech

Python · scikit-learn (GradientBoosting, IsotonicRegression, LogisticRegression) · NumPy · pandas · Vercel serverless Python · vanilla JS dashboard

## Author

**Rabel Fatima** · AI Engineer (AI Agents, RAG & Automation)

[Portfolio](https://rabel-fatima.vercel.app/) · [LinkedIn](https://www.linkedin.com/in/rabelfatima/) · [GitHub](https://github.com/rabelfatima1010-cmd)

## License

MIT, see [LICENSE](LICENSE).
