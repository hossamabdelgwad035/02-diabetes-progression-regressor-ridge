import streamlit as st, pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score
st.title("Diabetes Progression Regressor (Ridge)")
d = load_diabetes(as_frame=True)
a = st.sidebar.slider("Ridge alpha", 0.0, 10.0, 1.0)
m = Ridge(alpha=a)
st.metric("5-fold CV R²", round(cross_val_score(m, d.data, d.target, cv=5).mean(), 3))
m.fit(d.data, d.target)
v = [st.sidebar.slider(c, float(d.data[c].min()), float(d.data[c].max()), 0.0) for c in d.data.columns]
st.metric("Predicted progression", round(m.predict(pd.DataFrame([v], columns=d.data.columns))[0], 1))
st.bar_chart(pd.Series(m.coef_, index=d.data.columns))
