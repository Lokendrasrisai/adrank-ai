
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

import streamlit as st
import plotly.express as px
from src.data import generate_data
from src.model import train_models, precision_at_k

st.set_page_config(page_title='AdRank AI', layout='wide')

st.title('AdRank AI')
st.subheader('User Behavior Modeling & Ad Ranking Engine')

df = generate_data()
ranked, auc, ll = train_models(df)

m1,m2,m3 = st.columns(3)
m1.metric('CTR AUC', f'{auc:.3f}')
m2.metric('Log Loss', f'{ll:.3f}')
m3.metric('Precision@10', f'{precision_at_k(ranked.rank_score, ranked.clicked, 10):.3f}')

tabs = st.tabs(['Top Ranked Ads','Analytics'])

with tabs[0]:
    st.dataframe(
        ranked.sort_values('rank_score', ascending=False).head(20),
        use_container_width=True,
        hide_index=True
    )

with tabs[1]:
    fig = px.scatter(
        ranked,
        x='pred_ctr',
        y='pred_cvr',
        color='device',
        size='bid',
        title='Predicted CTR vs CVR'
    )
    st.plotly_chart(fig, use_container_width=True)
