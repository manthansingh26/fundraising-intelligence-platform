import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import joblib
import matplotlib.pyplot as plt
from pathlib import Path
from src.predict import predict_donor_probabilities
from src.explain import explain_single_donor

# Page configuration
st.set_page_config(
    page_title="Fundraising Intelligence Platform",
    page_icon="🐾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional look
st.markdown("""
    <style>
    .main-header {font-size: 2.5rem; color: #2E8B57; margin-bottom: 0.5rem;}
    .subheader {color: #1E4D2B; font-weight: 600;}
    .metric-card {background-color: #f0f8f4; padding: 1rem; border-radius: 10px; border: 1px solid #d4edda;}
    </style>
""", unsafe_allow_html=True)

st.title("🐾 Animal Advocacy Fundraising Intelligence")
st.markdown("**AI-Powered Donor Propensity Prediction** — Helping animal advocacy organizations identify supporters most likely to donate again.")

# Sidebar
with st.sidebar:
    st.header("🐾 Navigation")
    st.info("This tool helps nonprofits predict donor behavior using machine learning.")
    
    st.markdown("### Quick Links")
    st.markdown("- [Make Predictions](#make-predictions)")
    st.markdown("- [Model Performance](#model-performance)")
    st.markdown("- [Explain Predictions](#explain-predictions)")
    st.markdown("- [How to Use](#how-to-use)")
    
    st.divider()
    if Path("models/catboost_donor_prediction.joblib").exists():
        st.success("✅ Model Loaded")
    else:
        st.error("❌ Model not found. Train it first.")

# Load metrics if available
def load_metrics():
    metrics_path = Path("models/model_metrics.joblib")
    if metrics_path.exists():
        return joblib.load(metrics_path)
    return None

# Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Make Predictions", 
    "📈 Model Performance", 
    "🔍 Explain Predictions",
    "📖 How to Use"
])

# Tab 1: Predictions
with tab1:
    st.subheader("📤 Upload Donor Data")
    st.caption("Upload a CSV file containing donor information. The model will predict the likelihood each person donates again.")
    
    col_info, col_sample = st.columns([3, 2])
    with col_info:
        st.info("""
        **Required columns**: `age`, `income`, `previous_donations`, `total_donated`, 
        `last_donation_days_ago`, `animal_cause_interest`, `engagement_score`
        """)
    
    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"],
        help="Upload your donor list. Sample available in data/sample_donors.csv",
        key="uploader"
    )
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.success(f"✅ Successfully loaded **{len(df)} donor records**")
            
            with st.spinner("🔮 Running CatBoost predictions..."):
                results, model, processed_data = predict_donor_probabilities(df.copy())
            
            # Results summary
            st.subheader("📋 Prediction Results")
            high_value = len(results[results["donation_probability"] > 0.7])
            
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                st.metric("Total Donors", len(results))
            with col_b:
                st.metric("High Propensity (>70%)", high_value, f"{(high_value/len(results)*100):.1f}%")
            with col_c:
                st.metric("Avg. Propensity", f"{results['donation_probability'].mean():.1%}")
            
            # Display table
            st.dataframe(
                results.sort_values("donation_probability", ascending=False).round(4),
                use_container_width=True,
                hide_index=True
            )
            
            # Charts
            col_chart1, col_chart2 = st.columns(2)
            with col_chart1:
                fig_hist = px.histogram(
                    results, x="donation_probability", nbins=30,
                    title="Distribution of Predicted Donation Probabilities",
                    color_discrete_sequence=["#2E8B57"]
                )
                st.plotly_chart(fig_hist, use_container_width=True)
            
            with col_chart2:
                fig_pie = px.pie(
                    names=["Likely to Donate", "Unlikely"], 
                    values=[high_value, len(results)-high_value],
                    title="Donor Segmentation",
                    color_discrete_sequence=["#2E8B57", "#FF6B6B"]
                )
                st.plotly_chart(fig_pie, use_container_width=True)
            
            # Download
            csv = results.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download Full Predictions",
                data=csv,
                file_name="donor_propensity_predictions.csv",
                mime="text/csv",
                use_container_width=True
            )
            
        except Exception as e:
            st.error(f"❌ Error processing file: {str(e)}")
            st.info("Please check that your CSV contains the required columns and try again.")
    else:
        st.info("👆 **Upload a donor CSV file to generate predictions**")
        st.caption("💡 Tip: Start with `data/sample_donors.csv` to test the tool.")

# Tab 2: Model Performance
with tab2:
    st.subheader("📊 Model Performance")
    metrics = load_metrics()
    
    if metrics:
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Accuracy", f"{metrics['accuracy']:.1%}", help="Overall correctness of predictions")
        with col2:
            st.metric("Precision", f"{metrics['precision']:.1%}", help="Of those predicted to donate, how many actually would")
        with col3:
            st.metric("Recall", f"{metrics['recall']:.1%}", help="Of actual donors, how many were correctly identified")
        with col4:
            st.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}", help="Model's ability to distinguish donors from non-donors")
        
        st.divider()
        
        # Confusion Matrix
        cm = metrics.get("confusion_matrix", [[0,0],[0,0]])
        cm_df = pd.DataFrame(cm, index=["Actual Negative", "Actual Positive"], 
                           columns=["Predicted Negative", "Predicted Positive"])
        
        st.subheader("Confusion Matrix")
        fig_cm = px.imshow(
            cm_df, text_auto=True, color_continuous_scale="Blues",
            title="Model Confusion Matrix"
        )
        st.plotly_chart(fig_cm, use_container_width=True)
        
        st.info("**Note**: Current metrics are based on the small sample dataset. In production, these would be validated on larger real-world data from animal advocacy campaigns.")
    else:
        st.warning("No saved metrics found. Please retrain the model using `python -m src.train_model`")

# Tab 3: Explain Predictions (SHAP)
with tab3:
    st.subheader("🔍 Model Explainability with SHAP")
    st.write("Understand **why** the model made a specific prediction for any donor.")
    
    uploaded_file_exp = st.file_uploader(
        "Upload donor data for explanation", 
        type=["csv"], 
        key="explain_uploader",
        help="Same format as prediction tab"
    )
    
    if uploaded_file_exp is not None:
        try:
            df_exp = pd.read_csv(uploaded_file_exp)
            st.success(f"Loaded {len(df_exp)} records for explanation")
            
            donor_index = st.slider(
                "Select a donor to explain (by row index)", 
                0, len(df_exp)-1, 0,
                help="Choose which donor's prediction you want to understand"
            )
            
            with st.spinner("Calculating SHAP explanation..."):
                explanation = explain_single_donor(df_exp, donor_index)
            
            if explanation:
                st.subheader(f"Explanation for Donor {explanation.get('row_data', {}).get('donor_id', donor_index)}")
                st.metric("Predicted Probability", f"{explanation['probability']:.1%}")
                
                # Display key factors
                st.subheader("Top Contributing Factors")
                shap_df = pd.DataFrame({
                    "Feature": explanation["feature_names"],
                    "SHAP Impact": explanation["shap_values"][0]
                }).sort_values("SHAP Impact", ascending=False)
                
                st.dataframe(shap_df.head(8), use_container_width=True)
                
                # SHAP Waterfall Plot
                fig, ax = plt.subplots(figsize=(10, 6))
                shap.waterfall_plot(
                    shap.Explanation(
                        values=explanation["shap_values"][0],
                        base_values=explanation["expected_value"],
                        data=explanation["row_data"],
                        feature_names=explanation["feature_names"]
                    ),
                    max_display=8,
                    show=False
                )
                st.pyplot(fig)
                
                st.caption("**How to read this chart**: Red bars push prediction higher (more likely to donate). Blue bars push it lower. The length shows magnitude of impact.")
                
        except Exception as e:
            st.error(f"Could not generate explanation: {str(e)}")
            st.info("Make sure the model is trained and the file has the correct columns.")

# Tab 4: How to Use (for non-technical users)
with tab4:
    st.subheader("📖 How to Use This Tool")
    st.markdown("""
    ### For Animal Advocacy Staff (No Technical Background Needed)
    
    1. **Prepare Your Data**
       - Export your donor list from your CRM or spreadsheet
       - Make sure it includes basic information like age, past donations, and engagement scores
    
    2. **Get Predictions**
       - Go to the **"Make Predictions"** tab
       - Upload your CSV file
       - The AI will instantly tell you who is most likely to donate again
    
    3. **Focus Your Efforts**
       - Prioritize donors with **high probability scores** (>70%)
       - These are your best prospects for major gifts, recurring donations, or legacy giving
    
    4. **Understand the "Why"**
       - Use the **"Explain Predictions"** tab to see what factors influenced each score
       - Common drivers include recent donations, high engagement, and cause alignment
    
    ### What the Model Looks At
    - How recently someone donated (recency)
    - How much and how often they've given before
    - Their level of engagement with your cause
    - Demographic signals (income bracket, age)
    
    **This tool was built specifically for animal advocacy organizations** to help you rescue more animals by raising funds more effectively.
    """)
    
    st.divider()
    st.caption("💡 **Pro Tip**: Start with the sample data in `data/sample_donors.csv` to explore the tool before using your real donor data.")

# Footer
st.markdown("---")
st.caption("Fundraising Intelligence Platform for Animal Advocacy • Powered by CatBoost + SHAP • Open Source for Good")
st.caption("Version 0.2.0 | Model explainability and performance metrics added")
