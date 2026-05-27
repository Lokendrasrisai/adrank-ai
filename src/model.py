
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, log_loss
import numpy as np

FEATURES = ['age','session_time','past_click_rate','ad_quality','bid','device']

def train_models(df):
    X = df[FEATURES]
    y = df['clicked']

    pre = ColumnTransformer([
        ('cat', OneHotEncoder(handle_unknown='ignore'), ['device']),
        ('num', 'passthrough', ['age','session_time','past_click_rate','ad_quality','bid'])
    ])

    model = Pipeline([
        ('pre', pre),
        ('clf', RandomForestClassifier(n_estimators=100, random_state=42))
    ])

    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42)

    model.fit(X_train,y_train)
    probs = model.predict_proba(X_test)[:,1]

    out = df.copy()
    out['pred_ctr'] = model.predict_proba(X)[:,1]
    out['pred_cvr'] = (out['pred_ctr']*0.7 + out['ad_quality']*0.3).clip(0,1)
    out['rank_score'] = 0.5*out['pred_ctr'] + 0.35*out['pred_cvr'] + 0.15*(out['bid']/out['bid'].max())

    return out, roc_auc_score(y_test, probs), log_loss(y_test, probs)

def precision_at_k(scores, labels, k=10):
    idx = np.argsort(scores)[::-1][:k]
    return labels.iloc[idx].mean()
