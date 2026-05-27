
import numpy as np
import pandas as pd

def generate_data(n=5000, seed=42):
    rng = np.random.default_rng(seed)
    age = rng.integers(18,65,n)
    session_time = rng.normal(8,3,n).clip(1,30)
    past_click_rate = rng.uniform(0,1,n)
    ad_quality = rng.uniform(0,1,n)
    bid = rng.uniform(0.5,8,n)
    device = rng.choice(['mobile','desktop','tablet'], n, p=[0.6,0.3,0.1])

    ctr_signal = 0.3*ad_quality + 0.35*past_click_rate + 0.15*(bid/8)
    ctr_prob = 1/(1+np.exp(-(ctr_signal*5-2.2)))
    clicked = rng.binomial(1, ctr_prob)

    cvr_signal = 0.45*clicked + 0.25*ad_quality
    cvr_prob = 1/(1+np.exp(-(cvr_signal*5-3)))
    converted = rng.binomial(1, cvr_prob)

    return pd.DataFrame({
        'age': age,
        'session_time': session_time,
        'past_click_rate': past_click_rate,
        'ad_quality': ad_quality,
        'bid': bid,
        'device': device,
        'clicked': clicked,
        'converted': converted
    })
