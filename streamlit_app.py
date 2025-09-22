import streamlit as st
import pandas as pd
import pickle

# Set page config
st.set_page_config(
    page_title="🚢 Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered"
)

@st.cache_resource
def load_model():
    """Load the trained model and encoder"""
    with open('titanic_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('label_encoder.pkl', 'rb') as f:
        encoder = pickle.load(f)
    return model, encoder



def main():
    st.title("🚢 Titanic Survival Predictor")
    st.write("Predict passenger survival based on their characteristics")
    
    # Load model
    try:
        model = load_model()
    except FileNotFoundError:
        st.error("Model files not found. Run the training notebook first!")
        return
    
    # Create input form
    with st.form("passenger_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            pclass = st.selectbox("Class", [1, 2, 3], help="1=First, 2=Second, 3=Third")
            sex = st.selectbox("Sex", ["male", "female"])
            age = st.number_input("Age", 0, 100, 30)
            
        with col2:
            sibsp = st.number_input("Siblings/Spouses", 0, 10, 0)
            parch = st.number_input("Parents/Children", 0, 10, 0)
            fare = st.number_input("Fare (£)", 0.0, 1000.0, 50.0)
            embarked = st.selectbox("Embarked", ["S", "C", "Q"], 
                                  help="S=Southampton, C=Cherbourg, Q=Queenstown")
        
        submitted = st.form_submit_button("🔮 Predict", type="primary")
    
    if submitted:
        # Process input
        sex_encoded = 1 if sex == 'male' else 0
        embarked_encoded = {'S': 2, 'C': 0, 'Q': 1}[embarked]
        
        # Create feature array
        features = [[pclass, sex_encoded, age, sibsp, parch, fare, embarked_encoded]]
        
        # Make prediction
        prediction = model.predict(features)[0]
        probability = model.predict_proba(features)[0][1]
        
        # Show results
        if prediction == 1:
            st.success(f"✅ **SURVIVED** (Probability: {probability:.1%})")
            st.balloons()
        else:
            st.error(f"**DID NOT SURVIVE** (Probability: {probability:.1%})")
    

if __name__ == "__main__":
    main()