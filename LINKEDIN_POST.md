🛡️ I built CODShield AI, a machine-learning system that predicts which Cash-on-Delivery orders will be refused or returned *before* they are shipped.

Every online seller in Pakistan knows this problem. A big share of COD orders come back: fake orders, "I didn't order this", or the customer simply isn't home. The seller pays the courier both ways, and the stock sits in transit for a week.

So I built a tool that scores every order at checkout and answers three questions:
1️⃣ How likely is this order to come back? (a calibrated probability, not a vague score)
2️⃣ Why? (per-order reasons: unverified phone, vague address, a 2 AM Instagram order, a high-return city…)
3️⃣ What should I do? Ship it, call or WhatsApp to confirm, or ask for an advance. It picks whichever has the lowest *expected cost* for that seller.

📊 Results on 12,000 held-out orders:
• ROC-AUC 0.78 (5-fold CV 0.780 ± 0.007), beating a logistic-regression baseline
• Reviewing just the riskiest 30% of orders catches 61% of all returns
• Return-related losses down 23.6%, about PKR 35,000 saved per 1,000 orders, after counting call costs and the buyers lost by asking for an advance

⚙️ Engineering choices I'm proud of:
• Training and serving share the same feature code, so there's no train/serve skew
• I exported the scikit-learn gradient-boosting model to pure Python. The Vercel function runs without numpy or sklearn, at about 0.2 ms per order, and a parity test checks it matches sklearn to 1e-15
• Isotonic calibration plus decision theory instead of an arbitrary 0.5 threshold. Change your courier cost or margin and the policy adapts without retraining
• Exact per-order explanations using tree-path attribution
• Built-in data-drift monitoring (Population Stability Index) that tells the seller when the model needs retraining
• A REST API that handles up to 2,000 orders per call, ready for a store webhook, with GitHub Actions CI on every push

Transparency note: there's no public COD returns dataset, so I trained it on 60,000 synthetic orders simulated from real Pakistani COD patterns. The custom version retrains on a store's own order history.

🔗 Live demo: https://codshield-ai.vercel.app
💻 Code: https://github.com/rabelfatima1010-cmd/codshield-ai

If you run an online store, or work with e-commerce brands that struggle with COD returns, I'm offering a version trained on your own data with Shopify/WooCommerce and courier integration. DM me.

#MachineLearning #Python #ArtificialIntelligence #Ecommerce #DataScience #ScikitLearn #Pakistan #Vercel #MLOps #BuildInPublic
