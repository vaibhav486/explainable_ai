import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import shap
import lime
import lime.lime_tabular

# Page configuration
st.set_page_config(
    page_title="XAI-IDS: Explainable AI Intrusion Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Cyber-Security Theme Styling
st.markdown("""
<style>
    html {
        scroll-behavior: smooth;
        overflow-anchor: none !important;
    }
    /* Dark Cyber Theme Styling */
    .reportview-container {
        background-color: #0b0f19;
    }
    .main {
        background-color: #0b0f19;
        color: #e2e8f0;
    }
    /* Cards for metrics */
    .metric-card {
        background: linear-gradient(135deg, #131a2c 0%, #1e293b 100%);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 20px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
        transition: transform 0.3s ease;
    }
    .metric-card:hover {
        transform: translateY(-5px);
        border-color: #00ff66;
    }
    /* Neon colors */
    .neon-text-green {
        color: #00ff66;
        text-shadow: 0 0 10px rgba(0, 255, 102, 0.4);
        font-weight: bold;
    }
    .neon-text-red {
        color: #ff3366;
        text-shadow: 0 0 10px rgba(255, 51, 102, 0.4);
        font-weight: bold;
    }
    .neon-text-blue {
        color: #00e5ff;
        text-shadow: 0 0 10px rgba(0, 229, 255, 0.4);
        font-weight: bold;
    }
    /* App Title */
    .app-title {
        background: linear-gradient(90deg, #00ff66 0%, #00e5ff 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.8rem;
        font-weight: 800;
        line-height: 1.3;
        padding: 5px 0;
        margin-bottom: 0.2rem;
        text-shadow: 0 4px 15px rgba(0, 229, 255, 0.2);
    }
</style>
""", unsafe_allow_html=True)

# Datasets top features mapping
FEATURES_MAP = {
    "iot23": ['ts', 'duration', 'orig_pkts', 'conn_state_S0', 'Unnamed: 0', 'orig_ip_bytes', 'proto_tcp'],
    "ctu13": [
        'Flow IAT Min', 'Init Bwd Win Byts', 'Unnamed: 0', 'Pkt Len Std', 'Fwd Pkt Len Min',
        'Down/Up Ratio', 'Flow IAT Std', 'Flow Byts/s', 'Fwd Pkts/s', 'Bwd IAT Min',
        'Flow IAT Mean', 'Bwd Header Len', 'FIN Flag Cnt', 'Bwd Pkt Len Min',
        'Flow IAT Max', 'Flow Duration', 'Fwd Header Len', 'Fwd Pkt Len Max',
        'Pkt Len Max', 'Bwd IAT Tot'
    ],
    "cicids2017": [
        'Destination Port', 'min_seg_size_forward', 'Init_Win_bytes_backward', 'Init_Win_bytes_forward',
        'Flow Duration', 'Fwd IAT Min', 'Bwd Packets/s', 'Flow IAT Min', 'PSH Flag Count',
        'Fwd Packet Length Max', 'Fwd Header Length', 'Flow Bytes/s', 'Bwd Packet Length Min',
        'Packet Length Mean', 'Bwd Packet Length Mean', 'Flow IAT Max', 'Total Fwd Packets',
        'Bwd Packet Length Std', 'Fwd IAT Max', 'Total Length of Fwd Packets'
    ]
}

# Human readable features descriptions for UI hints
DESCRIPTIONS_MAP = {
    'ts': 'Timestamp of the connection log',
    'duration': 'Connection duration in seconds',
    'orig_pkts': 'Count of packets sent by the source/originator',
    'conn_state_S0': 'Connection state S0 (1 = connection attempt seen, no reply; 0 = other)',
    'orig_ip_bytes': 'Number of IP payload bytes sent from originator',
    'proto_tcp': 'Protocol TCP flag (1 = TCP; 0 = other)',
    'Destination Port': 'Destination port number of the connection',
    'Flow Duration': 'Duration of the flow in microseconds',
    'Total Fwd Packets': 'Total packets in the forward direction',
    'Init_Win_bytes_forward': 'Initial TCP window size in bytes (forward direction)',
    'Init_Win_bytes_backward': 'Initial TCP window size in bytes (backward direction)',
    'Flow Bytes/s': 'Transmission rate of bytes per second',
    'min_seg_size_forward': 'Minimum segment size observed in forward packets',
    'Down/Up Ratio': 'Ratio of incoming to outgoing packets'
}

# Sidebar inputs configuration helper
def get_feature_bounds(feature):
    if feature == 'ts':
        return 1.5e9, 1.6e9, 1.547e9
    elif 'duration' in feature.lower() or 'duration' in feature:
        return 0.0, 86400.0, 10.0
    elif 'pkts' in feature.lower() or 'packets' in feature.lower():
        return 0, 100000, 15
    elif 'bytes' in feature.lower() or 'byts' in feature.lower():
        return 0.0, 1e9, 1000.0
    elif 'port' in feature.lower() or 'Port' in feature:
        return 0, 65535, 80
    elif 'state' in feature.lower() or 'proto' in feature.lower() or 'ratio' in feature.lower() or 'flag' in feature.lower():
        return 0.0, 100.0, 0.0
    elif 'unnamed' in feature.lower() or feature == 'Unnamed: 0':
        return 0.0, 1e7, 1000.0
    else:
        return 0.0, 1e6, 100.0

@st.cache_resource
def load_model_assets(dataset_name):
    """Load pre-trained model, scaler, background train data and labels metadata."""
    model_path = f"models/model_{dataset_name}.pkl"
    scaler_path = f"models/scaler_{dataset_name}.pkl"
    bg_path = f"models/bg_train_{dataset_name}.pkl"
    labels_path = f"models/labels_{dataset_name}.txt"
    
    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        return None, None, None, None
        
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    bg_data = joblib.load(bg_path) if os.path.exists(bg_path) else None
    
    with open(labels_path, 'r') as f:
        labels = [line.strip() for line in f.readlines()]
        
    return model, scaler, bg_data, labels

# App Title & UI Layout
st.markdown('''
<div style="display: flex; align-items: center; gap: 15px; margin-bottom: 10px;">
    <span style="font-size: 3rem; line-height: 1;">🛡️</span>
    <h1 class="app-title" style="margin: 0;">XAI-IDS: Explainable AI Intrusion Detection</h1>
</div>
''', unsafe_allow_html=True)
st.markdown("##### Real-Time Network Threat Analysis and Model Interpretation using SHAP and LIME.")
st.write("---")

# Sidebar
st.sidebar.image("https://img.icons8.com/nolan/96/shield.png", width=70)
st.sidebar.title("Configuration Center")

selected_dataset = st.sidebar.selectbox(
    "Select Network Scenario/Dataset",
    ["IoT-23 (IoT Botnet & Malware)", "CTU-13 (Botnet & Normal)", "CICIDS2017 (Adversarial Attacks)"],
    index=0
)

# Decode dataset ID name
ds_id = "iot23"
if "CTU-13" in selected_dataset:
    ds_id = "ctu13"
elif "CICIDS2017" in selected_dataset:
    ds_id = "cicids2017"

# Load pre-trained models
model, scaler, bg_data, labels = load_model_assets(ds_id)

if model is None:
    st.error(f"❌ Pickled model/scaler files not found in the `./models` directory for `{ds_id}` dataset.")
    st.info("💡 Please run the `train_models.py` training script first to generate and save the demo models!")
    st.code("python train_models.py")
    st.stop()

# Info block in sidebar
st.sidebar.markdown(f"**Target Threat Classes:**")
for l in labels:
    st.sidebar.markdown(f"- `{l}`")

input_mode = st.sidebar.radio("Input Vector Mode", ["Manual Parameters", "Batch CSV Log Upload"])

features = FEATURES_MAP[ds_id]

# Core App Logic based on Input Mode
if input_mode == "Manual Parameters":
    st.markdown("### 📥 Connection Log Parameter Settings")
    st.write("Configure the sliding scales below representing the network packet state variables:")
    
    # Render dynamic sliders/number input columns
    inputs = {}
    cols = st.columns(3)
    for i, feat in enumerate(features):
        col = cols[i % 3]
        min_v, max_v, def_v = get_feature_bounds(feat)
        desc = DESCRIPTIONS_MAP.get(feat, feat)
        
        with col:
            if isinstance(def_v, int) and min_v >= 0 and max_v <= 65535:
                inputs[feat] = st.number_input(f"{feat}", min_value=int(min_v), max_value=int(max_v), value=int(def_v), help=desc)
            else:
                inputs[feat] = st.slider(f"{feat}", min_value=float(min_v), max_value=float(max_v), value=float(def_v), help=desc)

    # Prediction Action Button
    st.write("")
    if st.button("🚨 Analyze Network Connection", type="primary", use_container_width=True):
        # Scale Input Features
        input_df = pd.DataFrame([inputs])[features]
        input_scaled = scaler.transform(input_df)
        
        # Predictions
        pred_class_idx = model.predict(input_scaled)[0]
        pred_probs = model.predict_proba(input_scaled)[0]
        pred_label = labels[pred_class_idx]
        confidence = pred_probs[pred_class_idx] * 100
        
        # Threat assessment flag
        is_threat = pred_label.lower() not in ["benign", "normal", "normal traffic"]
        
        st.write("---")
        st.markdown("### 🔍 Security Threat Assessment")
        
        # Metrics Visual Representation
        col_res, col_score = st.columns(2)
        with col_res:
            if is_threat:
                html_str = f'<div class="metric-card"><h4 style="margin:0;">Classification Result:</h4><h1 class="neon-text-red" style="font-size:3rem; margin:10px 0;">🚨 THREAT: {pred_label}</h1></div>'
            else:
                html_str = f'<div class="metric-card"><h4 style="margin:0;">Classification Result:</h4><h1 class="neon-text-green" style="font-size:3rem; margin:10px 0;">✅ SAFE: {pred_label}</h1></div>'
            st.markdown(html_str, unsafe_allow_html=True)
            
        with col_score:
            prob_color = "neon-text-red" if is_threat else "neon-text-green"
            st.markdown(f'''
            <div class="metric-card">
                <h4 style="margin:0;">Detection Confidence:</h4>
                <h1 class="{prob_color}" style="font-size:3rem; margin:10px 0;">{confidence:.2f}%</h1>
            </div>
            ''', unsafe_allow_html=True)
            
        # Explanations Tab View
        st.write("")
        st.markdown("### 📊 Explainable AI (XAI) Dashboard")
        tab_shap, tab_lime = st.tabs(["SHAP (Global/Local Attribute Explanations)", "LIME (Local Interpretable Predictions)"])
        
        # SHAP TAB
        with tab_shap:
            st.markdown("#### **SHAP Model Explainer** (Log Odds Feature Contributions)")
            st.write(f"The SHAP horizontal bar graph below illustrates which parameters drove the prediction towards class **{pred_label}**.")
            
            # Select class to inspect SHAP values
            explain_class_idx = st.selectbox(
                "Select target class to inspect explanations:",
                range(len(labels)),
                format_func=lambda x: labels[x],
                index=int(pred_class_idx)
            )
            
            try:
                # Initialize SHAP explainer
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(input_scaled)
                
                # Check multidimensional list structure of SHAP values in multiclass outputs
                if isinstance(shap_values, list):
                    sample_shap = shap_values[explain_class_idx][0]
                else:
                    if len(shap_values.shape) == 3:
                        sample_shap = shap_values[0, :, explain_class_idx]
                    elif len(shap_values.shape) == 2:
                        sample_shap = shap_values[0] if len(labels) <= 2 else shap_values[0, :, explain_class_idx]
                    else:
                        sample_shap = shap_values[0]

                # Create customizable horizontal bar chart for safe rendering
                fig, ax = plt.subplots(figsize=(10, 4.5))
                # Styled theme colors
                colors = ['#ff3366' if val > 0 else '#00ff66' for val in sample_shap]
                y_pos = np.arange(len(features))
                
                ax.barh(y_pos, sample_shap, align='center', color=colors, edgecolor='#1e293b', height=0.6)
                ax.set_yticks(y_pos)
                ax.set_yticklabels(features, fontsize=10, color='#e2e8f0')
                ax.invert_yaxis()
                ax.set_xlabel('SHAP value (feature impact direction)', fontsize=10, color='#e2e8f0')
                ax.set_title(f'Feature Contributions to predict: {labels[explain_class_idx]}', fontsize=12, color='#00e5ff', fontweight='bold')
                
                # Dark theme chart backgrounds
                fig.patch.set_facecolor('#0f172a')
                ax.set_facecolor('#0f172a')
                ax.spines['bottom'].set_color('#334155')
                ax.spines['top'].set_color('#334155')
                ax.spines['left'].set_color('#334155')
                ax.spines['right'].set_color('#334155')
                ax.tick_params(colors='#e2e8f0')
                ax.grid(color='#1e293b', linestyle='--', alpha=0.5)
                
                st.pyplot(fig)
                
                # Add text insights
                st.info(f"💡 **Insight:** Features with **red bars** pushed the model closer to classifying this traffic log as **{labels[explain_class_idx]}**, while **green bars** pulled the model away from it.")
                
            except Exception as e:
                st.error(f"Error computing SHAP values: {e}")
                
        # LIME TAB
        with tab_lime:
            st.markdown("#### **LIME Local Tabular Explainer**")
            st.write("LIME builds local surrogate models to explain specific sample observations.")
            
            if bg_data is not None:
                try:
                    # Initialize LIME Tabular Explainer
                    explainer_lime = lime.lime_tabular.LimeTabularExplainer(
                        training_data=bg_data,
                        feature_names=features,
                        class_names=labels,
                        mode='classification',
                        random_state=42
                    )
                    
                    # Compute LIME instance explanation
                    with st.spinner("Generating local LIME explanation..."):
                        exp = explainer_lime.explain_instance(
                            data_row=input_scaled[0],
                            predict_fn=model.predict_proba,
                            num_features=len(features),
                            labels=(int(pred_class_idx),)
                        )
                        
                        # Render LIME interactive HTML natively inside Streamlit
                        st.components.v1.html(
                            exp.as_html(labels=(int(pred_class_idx),)), 
                            height=800, 
                            scrolling=False
                        )
                except Exception as e:
                    st.error(f"Error computing LIME explanations: {e}")
            else:
                st.warning("⚠️ Background training sample not found. LIME explainer requires dataset distributions.")

else:
    st.markdown("### 📂 Batch CSV Log Upload Analysis")
    st.write("Upload a CSV file containing connection logs. Columns must match the dataset feature list.")
    
    # Feature checklist hint
    with st.expander("Show expected CSV features"):
        st.code(",".join(features))
        
    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])
    if uploaded_file is not None:
        try:
            df_batch = pd.read_csv(uploaded_file)
            
            # Column checker
            missing_cols = [col for col in features if col not in df_batch.columns]
            if len(missing_cols) > 0:
                st.error(f"❌ Uploaded CSV is missing expected columns: {missing_cols}")
                st.stop()
                
            # Copy feature columns and replace text columns with LabelEncoder if applicable
            X_batch = df_batch[features].copy()
            for col in X_batch.columns:
                if X_batch[col].dtype == object or X_batch[col].dtype.name == 'category':
                    X_batch[col] = LabelEncoder().fit_transform(X_batch[col].astype(str))
                    
            # Scale data
            X_batch_scaled = scaler.transform(X_batch)
            
            # Predict
            preds = model.predict(X_batch_scaled)
            pred_labels = [labels[idx] for idx in preds]
            
            df_result = df_batch.copy()
            df_result['Predicted Class'] = pred_labels
            
            # Display stats & graphs
            st.markdown("#### **Batch Metrics Summary**")
            col_tbl, col_chrt = st.columns([2, 1])
            
            with col_tbl:
                st.dataframe(df_result, height=400)
                
            with col_chrt:
                # Plot threat distribution counts
                counts = pd.Series(pred_labels).value_counts()
                fig, ax = plt.subplots(figsize=(4.5, 4))
                colors = ['#ff3366', '#00ff66', '#00e5ff', '#ffcc00', '#9933ff', '#ff6600', '#ff00ff']
                
                ax.pie(counts, labels=counts.index, autopct='%1.1f%%', colors=colors[:len(counts)], textprops={'color':'#e2e8f0'})
                fig.patch.set_facecolor('#0f172a')
                ax.set_facecolor('#0f172a')
                ax.set_title("Traffic Distribution", color='#00e5ff', fontweight='bold')
                st.pyplot(fig)
                
            # Individual row inspector
            st.write("---")
            st.markdown("#### **Inspect Individual Row Explanations**")
            row_idx = st.number_input("Select Row Index to analyze with XAI:", min_value=0, max_value=len(df_batch)-1, value=0)
            
            selected_row_scaled = X_batch_scaled[row_idx:row_idx+1]
            selected_row_pred = preds[row_idx]
            selected_row_label = labels[selected_row_pred]
            
            st.markdown(f"Row **{row_idx}** Classified as: **{selected_row_label}**")
            
            # Render SHAP Force plot/Matplotlib bar plot for the selected batch row
            try:
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(selected_row_scaled)
                
                if isinstance(shap_values, list):
                    sample_shap = shap_values[selected_row_pred][0]
                else:
                    if len(shap_values.shape) == 3:
                        sample_shap = shap_values[0, :, selected_row_pred]
                    elif len(shap_values.shape) == 2:
                        sample_shap = shap_values[0] if len(labels) <= 2 else shap_values[0, :, selected_row_pred]
                    else:
                        sample_shap = shap_values[0]

                fig, ax = plt.subplots(figsize=(10, 4.5))
                bar_colors = ['#ff3366' if val > 0 else '#00ff66' for val in sample_shap]
                y_pos = np.arange(len(features))
                
                ax.barh(y_pos, sample_shap, align='center', color=bar_colors, edgecolor='#1e293b', height=0.6)
                ax.set_yticks(y_pos)
                ax.set_yticklabels(features, fontsize=10, color='#e2e8f0')
                ax.invert_yaxis()
                ax.set_xlabel('SHAP value (impact direction)', fontsize=10, color='#e2e8f0')
                ax.set_title(f'Row {row_idx} SHAP Explanation for Class: {selected_row_label}', fontsize=12, color='#00e5ff', fontweight='bold')
                
                fig.patch.set_facecolor('#0f172a')
                ax.set_facecolor('#0f172a')
                ax.spines['bottom'].set_color('#334155')
                ax.spines['top'].set_color('#334155')
                ax.spines['left'].set_color('#334155')
                ax.spines['right'].set_color('#334155')
                ax.tick_params(colors='#e2e8f0')
                ax.grid(color='#1e293b', linestyle='--', alpha=0.5)
                
                st.pyplot(fig)
                
            except Exception as e:
                st.error(f"Error rendering batch SHAP graph: {e}")
                
        except Exception as e:
            st.error(f"Error reading or analyzing the uploaded CSV file: {e}")
