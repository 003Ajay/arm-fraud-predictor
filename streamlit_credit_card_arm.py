"""
Standalone Streamlit app — Rule-based Fraud Predictor using Association Rules (ARM)

Features:
- Upload creditcard.csv (or provide local path)
- Discretizes Amount and Time into categories
- Runs Apriori on fraud transactions and generates association rules
- User provides a new transaction via form (select Amount category and Time category)
- App finds matching rules whose antecedents are satisfied by the user's input
- Shows matched rules sorted by confidence and lift and gives a verdict

Run with:
    streamlit run streamlit_arm_predictor.py

Dependencies:
    pip install streamlit pandas mlxtend matplotlib
"""

import streamlit as st
import pandas as pd
import numpy as np
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules
import io
import time

st.set_page_config(page_title="ARM Rule-based Fraud Predictor", layout="centered")
st.title("⚖️ ARM Rule-based Fraud Predictor (Standalone)")
st.markdown(
    "This app learns association rules from fraud transactions and uses them to judge a new transaction based on `Amount` and `Time` categories."
)

# -------------------------------
# Sidebar: Upload + Parameters
# -------------------------------
st.sidebar.header("Data & Apriori Parameters")
uploaded_file = st.sidebar.file_uploader("Upload creditcard.csv", type=["csv"]) 
local_path = st.sidebar.text_input("Or local path to creditcard.csv (optional)")
min_support = st.sidebar.slider("Min support", 0.01, 0.5, 0.05, 0.01)
min_confidence = st.sidebar.slider("Min confidence for rule generation", 0.1, 1.0, 0.3, 0.05)
min_lift = st.sidebar.slider("Min lift to consider strong rules", 0.5, 5.0, 1.0, 0.1)
use_cached_rules = st.sidebar.checkbox("Load rules from uploaded CSV (if available)")

# -------------------------------
# Load Data
# -------------------------------
@st.cache_data
def load_df_from_buffer(buf, path=None):
    if buf is not None:
        return pd.read_csv(buf)
    elif path:
        return pd.read_csv(path)
    else:
        return None

if uploaded_file is None and local_path.strip() == "":
    st.info("Upload your creditcard.csv (or provide a local path) to train the ARM rules.")
    st.stop()

with st.spinner('Loading dataset...'):
    try:
        df = load_df_from_buffer(uploaded_file, path=local_path.strip() if local_path.strip()!='' else None)
        time.sleep(0.2)
    except Exception as e:
        st.error(f"Failed to load CSV: {e}")
        st.stop()

st.success(f"Loaded dataset with {df.shape[0]} rows and {df.shape[1]} columns")

if 'Class' not in df.columns:
    st.error("Dataset must contain a 'Class' column (0 = legit, 1 = fraud).")
    st.stop()

# -------------------------------
# Discretize
# -------------------------------
st.markdown("### Discretize Amount and Time into categories")
amount_max = df['Amount'].max() if 'Amount' in df.columns else 0
time_max = df['Time'].max() if 'Time' in df.columns else 0

amount_bins = [0, 50, 200, 1000, amount_max]
amount_labels = ['Low','Medium','High','Very High']

time_bins = [0, 20000, 40000, 60000, time_max]
time_labels = ['Morning','Afternoon','Evening','Night']

try:
    df['Amount_cat'] = pd.cut(df['Amount'], bins=amount_bins, labels=amount_labels, include_lowest=True)
except Exception:
    df['Amount_cat'] = 'Unknown'

try:
    df['Time_cat'] = pd.cut(df['Time'], bins=time_bins, labels=time_labels, include_lowest=True)
except Exception:
    df['Time_cat'] = 'Unknown'

st.write("Sample of discretized categories:")
st.dataframe(df[['Amount','Amount_cat','Time','Time_cat','Class']].head())

# -------------------------------
# Build transactions from fraud records
# -------------------------------
fraud_df = df[df['Class'] == 1].copy()
if fraud_df.empty:
    st.warning("No fraud records in the dataset. Cannot build rules.")
    st.stop()

transactions = [[f"Amount:{r['Amount_cat']}", f"Time:{r['Time_cat']}" ] for _, r in fraud_df.iterrows()]

# -------------------------------
# Apriori and rules
# -------------------------------
st.markdown("### Learning association rules from fraud transactions")

@st.cache_data
def learn_rules(transactions, min_support, min_confidence):
    te = TransactionEncoder()
    te_ary = te.fit(transactions).transform(transactions)
    df_te = pd.DataFrame(te_ary, columns=te.columns_)
    frequent_itemsets = apriori(df_te, min_support=min_support, use_colnames=True)
    if frequent_itemsets.empty:
        return frequent_itemsets, pd.DataFrame()
    rules = association_rules(frequent_itemsets, metric='confidence', min_threshold=min_confidence)
    return frequent_itemsets, rules

frequent_itemsets, rules = learn_rules(transactions, min_support, min_confidence)
st.write(f"Discovered {frequent_itemsets.shape[0]} frequent itemsets and {rules.shape[0]} rules.")

if rules.empty:
    st.warning("No rules generated — try lowering min_support or min_confidence.")

# Filter strong rules
strong_rules = rules[(rules['lift'] >= min_lift) & (rules['confidence'] >= min_confidence)].copy()

# Prepare readable rule table
def rules_to_table(rules_df):
    out = rules_df.copy()
    out['antecedents_str'] = out['antecedents'].apply(lambda x: ', '.join(sorted(list(x))))
    out['consequents_str'] = out['consequents'].apply(lambda x: ', '.join(sorted(list(x))))
    return out[['antecedents_str','consequents_str','support','confidence','lift']].sort_values(['confidence','lift'], ascending=False).reset_index(drop=True)

with st.expander('Show all learned rules'):
    if rules.empty:
        st.write('No rules.')
    else:
        st.dataframe(rules_to_table(rules))

with st.expander('Show strong rules (filtered)'):
    if strong_rules.empty:
        st.write('No strong rules with current thresholds.')
    else:
        st.dataframe(rules_to_table(strong_rules))

# -------------------------------
# User input form for prediction
# -------------------------------
st.markdown("### 🔎 Predict on a new transaction (Rule-based)")
with st.form('predict_form'):
    st.write('Enter transaction details:')
    amt_choice = st.selectbox('Amount category', options=amount_labels)
    time_choice = st.selectbox('Time category', options=time_labels)
    submitted = st.form_submit_button('Check for Fraud')

if submitted:
    user_items = {f"Amount:{amt_choice}", f"Time:{time_choice}"}
    st.write('User items:', ', '.join(sorted(list(user_items))))

    # Find matching rules: antecedents subset of user_items
    matched = []
    for _, r in rules.iterrows():
        antecedent = set(r['antecedents'])
        consequents = set(r['consequents'])
        if antecedent.issubset(user_items):
            matched.append({
                'antecedents': ', '.join(sorted(list(antecedent))),
                'consequents': ', '.join(sorted(list(consequents))),
                'support': float(r['support']),
                'confidence': float(r['confidence']),
                'lift': float(r['lift'])
            })

    matched_df = pd.DataFrame(matched)
    if matched_df.empty:
        st.info('No learned rule explicitly matches the provided transaction items.')
        # fallback heuristic: check if single-item antecedents match
        single_matches = []
        for _, r in rules.iterrows():
            antecedent = set(r['antecedents'])
            if len(antecedent)==1 and (list(antecedent)[0] in user_items):
                single_matches.append({
                    'antecedents': ', '.join(sorted(list(antecedent))),
                    'consequents': ', '.join(sorted(list(r['consequents']))),
                    'support': float(r['support']),
                    'confidence': float(r['confidence']),
                    'lift': float(r['lift'])
                })
        if single_matches:
            st.write('However, there are single-item rules that match one of the entered categories:')
            st.dataframe(pd.DataFrame(single_matches).sort_values('confidence', ascending=False).reset_index(drop=True))
            best = pd.DataFrame(single_matches).sort_values('confidence', ascending=False).iloc[0]
            verdict = 'Likely Fraud' if best['confidence']>=0.5 or best['lift']>1.2 else 'Unclear / Low evidence'
            st.markdown(f"### Verdict: **{verdict}**")
        else:
            st.markdown('### Verdict: **No evidence from rules — transaction not flagged**')
    else:
        # show matched rules sorted by confidence then lift
        matched_df = matched_df.sort_values(['confidence','lift'], ascending=False).reset_index(drop=True)
        st.success(f"Found {matched_df.shape[0]} matching rule(s)")
        st.dataframe(matched_df)

        # Decide verdict based on top rule
        top = matched_df.iloc[0]
        if (top['confidence'] >= 0.5 and top['lift'] > 1.0) or top['lift'] > 1.5:
            verdict = 'Likely Fraud'
        elif top['confidence'] >= 0.4:
            verdict = 'Possibly Fraud — needs more checks'
        else:
            verdict = 'Unclear / Low evidence'
        st.markdown(f"### Verdict: **{verdict}**")
        st.write(f"Top rule confidence={top['confidence']:.2f}, lift={top['lift']:.2f}")

# -------------------------------
# Export rules
# -------------------------------
st.markdown('---')
if not rules.empty:
    csv_buf = io.StringIO()
    rules.to_csv(csv_buf, index=False)
    st.download_button('Download all rules (CSV)', csv_buf.getvalue(), file_name='rules.csv', mime='text/csv')

st.caption('Rule-based predictor uses patterns mined from fraud transactions. It is not a full ML classifier — use as an explainable heuristic.')
