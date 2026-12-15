"""
Generate a realistic *synthetic* dataset of Pakistani COD e-commerce orders.

No public dataset of COD returns exists, so we simulate one from domain
knowledge: city-level return behaviour, customer history, impulse-buy signals
(late-night, social-media, heavy discounts), address quality, phone
verification and partial advance payments. A hidden per-customer "return
propensity" drives both past and current returns, so first-time buyers are
genuinely harder to predict - just like in production.

Usage:  python ml/generate_data.py --rows 60000
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CITY_P = {
    "Karachi": (0.20, 0.22), "Lahore": (0.18, 0.20), "Islamabad": (0.08, 0.13),
    "Rawalpindi": (0.07, 0.17), "Faisalabad": (0.07, 0.24), "Multan": (0.06, 0.27),
    "Peshawar": (0.06, 0.29), "Quetta": (0.03, 0.34), "Hyderabad": (0.05, 0.27),
    "Sialkot": (0.04, 0.21), "Gujranwala": (0.05, 0.25), "Other": (0.11, 0.35),
}  # (share of orders, latent return rate)
CATEGORY = {  # share, median value PKR, risk effect
    "fashion": (0.35, 3200, 0.35), "electronics": (0.15, 8500, 0.20),
    "beauty": (0.18, 2100, 0.00), "home": (0.12, 4200, -0.20),
    "accessories": (0.20, 1700, 0.10),
}
CHANNEL = {"website": (0.30, 0.0), "social": (0.35, 0.45), "whatsapp": (0.15, 0.20),
           "marketplace": (0.20, -0.15)}
AREAS = ["Gulshan-e-Iqbal", "DHA Phase 5", "Model Town", "Johar Town", "G-11/2", "Saddar",
         "Satellite Town", "Nazimabad", "Bahria Town", "Cantt", "Hayatabad", "Shah Rukn-e-Alam",
         "Peoples Colony", "Wapda Town", "Clifton Block 2", "Korangi", "Iqbal Town"]
LANDMARKS = ["Jamia Masjid", "Allied Bank", "Imtiaz Store", "Govt School", "petrol pump",
             "City Hospital", "main chowk", "KFC", "Bilal Masjid"]


def logit(p):
    return np.log(p / (1 - p))


def make_address(rng, quality, city):
    area = rng.choice(AREAS)
    lm = rng.choice(LANDMARKS)
    if quality == 2:
        s = f"House {rng.integers(1, 900)}, Street {rng.integers(1, 40)}, {area}, {city}"
        return s + (f", near {lm}" if rng.random() < 0.5 else "")
    if quality == 1:
        return f"{area} near {lm}, {city}" if rng.random() < 0.7 else f"Flat {rng.integers(1, 30)} {area}"
    return rng.choice([area, f"near {lm}", city, f"{area} {city}"])


def generate(n: int, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cities = list(CITY_P)
    city = rng.choice(cities, n, p=[CITY_P[c][0] for c in cities])
    city_eff = np.array([logit(CITY_P[c][1]) - logit(0.22) for c in city])

    cats = list(CATEGORY)
    cat = rng.choice(cats, n, p=[CATEGORY[c][0] for c in cats])
    chans = list(CHANNEL)
    chan = rng.choice(chans, n, p=[CHANNEL[c][0] for c in chans])

    items = 1 + rng.poisson(0.8, n)
    med = np.array([CATEGORY[c][1] for c in cat])
    value = np.round(med * (0.6 + 0.55 * items) * rng.lognormal(0, 0.45, n), -1)

    propensity = rng.beta(1.6, 8.0, n)  # hidden customer trait
    is_new = rng.random(n) < 0.42
    prior_orders = np.where(is_new, 0, 1 + rng.negative_binomial(2, 0.35, n))
    prior_returns = rng.binomial(prior_orders, np.clip(propensity * 1.3, 0, 1))
    account_age = np.where(is_new, rng.exponential(12, n), 30 + rng.exponential(260, n)).astype(int)

    hour = np.where(rng.random(n) < 0.13, rng.integers(0, 6, n), rng.integers(8, 24, n))
    weekend = (rng.random(n) < 2 / 7).astype(int)
    discount = np.where(rng.random(n) < 0.4, 0, rng.choice([10, 15, 20, 25, 30, 40, 50, 60], n))
    verified_p = np.where(chan == "website", 0.7, np.where(chan == "marketplace", 0.65, 0.45))
    verified = (rng.random(n) < verified_p).astype(int)
    advance = (rng.random(n) < 0.08).astype(int)
    addr_q = rng.choice([2, 1, 0], n, p=[0.55, 0.30, 0.15])
    address = [make_address(rng, q, c) for q, c in zip(addr_q, city)]

    z = (
        -2.45
        + city_eff
        + np.array([CATEGORY[c][2] for c in cat])
        + np.array([CHANNEL[c][1] for c in chan])
        + 0.55 * is_new
        + 3.0 * (propensity - 0.17)
        + 1.6 * (prior_returns + 0.5) / (prior_orders + 2) * (~is_new)
        - 0.7 * ((prior_orders >= 5) & (prior_returns <= prior_orders * 0.1))
        + 0.45 * np.maximum(0, np.log(value / 3500))
        + 0.6 * (is_new & (value > 9000))
        + 0.55 * ((hour < 6) | (hour >= 23))
        + 0.012 * discount
        + np.where(addr_q == 0, 0.75, np.where(addr_q == 1, 0.25, -0.2))
        - 0.95 * verified
        - 1.5 * advance
        + 0.3 * (items >= 4)
        + 0.35 * (account_age < 3)
        + 0.1 * weekend
        # --- non-linear interactions seen in real COD operations
        + 0.8 * ((chan == "social") & ((hour < 6) | (hour >= 22)))          # impulse buys
        + 0.9 * (is_new & (verified == 0) & (addr_q == 0))                    # likely fake order
        + 0.6 * ((cat == "fashion") & (discount >= 40))                       # size/fit "try & refuse"
        + 0.7 * (np.isin(city, ["Other", "Quetta", "Peshawar"]) & (cat == "electronics"))
        - 0.6 * ((prior_orders >= 3) & (prior_returns == 0) & (verified == 1))
        + rng.normal(0, 0.45, n)
    )
    returned = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)

    return pd.DataFrame({
        "order_id": [f"ORD-{100000 + i}" for i in range(n)],
        "city": city, "order_value": value, "items_count": items, "category": cat,
        "channel": chan, "customer_prior_orders": prior_orders,
        "customer_prior_returns": prior_returns, "account_age_days": account_age,
        "order_hour": hour, "is_weekend": weekend, "discount_pct": discount,
        "address": address, "phone_verified": verified, "partial_advance": advance,
        "returned": returned,
    })


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=60000)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    out = Path(__file__).parent / "data"
    out.mkdir(exist_ok=True)
    df = generate(args.rows, args.seed)
    df.to_csv(out / "cod_orders.csv", index=False)
    # small unlabeled sample for the dashboard's "try a batch" button
    sample = generate(200, seed=99).drop(columns=["returned"])
    sample.to_csv(Path(__file__).parent.parent / "public" / "sample_orders.csv", index=False)
    print(f"rows={len(df)}  return_rate={df.returned.mean():.3f}")
    print(df.groupby("city").returned.mean().round(3).sort_values().to_string())
