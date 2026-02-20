from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import pickle
import os

app = Flask(__name__)
CORS(app)

# Global variables
model = None
label_encoders = {}
feature_columns = []

def calculate_bmi(weight_kg, height_cm):
    """Calculate BMI from weight and height"""
    height_m = height_cm / 100
    return weight_kg / (height_m ** 2)

def preprocess_data(df):
    """Preprocess the dataset"""
    # Handle target variable - convert to binary
    df['Are you Diabetic?'] = df['Are you Diabetic?'].replace({'Yes': 1, 'No': 0})
    df['Are you Diabetic?'] = pd.to_numeric(df['Are you Diabetic?'], errors='coerce')
    
    # Drop rows with missing target
    df = df.dropna(subset=['Are you Diabetic?'])
    
    # Fill missing family history with 'None'
    df['Family Diabetic history'] = df['Family Diabetic history'].fillna('None')
    
    # Simplify family history - check if any family member has diabetes
    df['Has_Family_History'] = df['Family Diabetic history'].apply(
        lambda x: 'Yes' if x != 'None' and x.lower() not in ['no', 'none', 'na'] else 'No'
    )
    
    # Calculate BMI
    df['BMI'] = df.apply(lambda row: calculate_bmi(row['Weight (in kg)'], row['Height (in cm)']), axis=1)
    
    # Simplify medical history
    df['Has_Medical_History'] = df['Any medical history you have (fill NO any if no such) '].apply(
        lambda x: 'No' if str(x).lower() in ['no', 'no any', 'na', 'not any', 'never', 'none'] else 'Yes'
    )
    
    return df

def train_model():
    """Train the diabetes prediction model"""
    global model, label_encoders, feature_columns
    
    try:
        # Load the dataset
        df = pd.read_csv('Diabetes_dataset.csv')
        print(f"Dataset loaded: {len(df)} rows")
        
        # Preprocess data
        df = preprocess_data(df)
        print(f"After preprocessing: {len(df)} rows")
        
        # Select features for the model
        feature_columns = [
            'Age (in years)',
            'Gender',
            'Has_Family_History',
            'Frequency of junk food consumed',
            'Frequency of Exercise',
            'Smoke/Drugs/Alcohol',
            'Average sleep hours',
            'BMI',
            'Has_Medical_History',
            'How frequent you travel?'
        ]
        
        X = df[feature_columns].copy()
        y = df['Are you Diabetic?']
        
        # Encode categorical variables
        categorical_cols = X.select_dtypes(include=['object']).columns
        
        for col in categorical_cols:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            label_encoders[col] = le
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Train model
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            min_samples_split=5,
            random_state=42,
            class_weight='balanced'
        )
        model.fit(X_train, y_train)
        
        # Evaluate
        train_accuracy = model.score(X_train, y_train)
        test_accuracy = model.score(X_test, y_test)
        
        print(f"Training accuracy: {train_accuracy:.2%}")
        print(f"Testing accuracy: {test_accuracy:.2%}")
        
        # Save model
        with open('diabetes_model.pkl', 'wb') as f:
            pickle.dump(model, f)
        with open('label_encoders.pkl', 'wb') as f:
            pickle.dump(label_encoders, f)
        with open('feature_columns.pkl', 'wb') as f:
            pickle.dump(feature_columns, f)
        
        print("Model saved successfully!")
        return True
        
    except Exception as e:
        print(f"Error training model: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def load_model():
    """Load the trained model"""
    global model, label_encoders, feature_columns
    
    try:
        if os.path.exists('diabetes_model.pkl'):
            with open('diabetes_model.pkl', 'rb') as f:
                model = pickle.load(f)
            with open('label_encoders.pkl', 'rb') as f:
                label_encoders = pickle.load(f)
            with open('feature_columns.pkl', 'rb') as f:
                feature_columns = pickle.load(f)
            print("Model loaded successfully!")
            return True
        else:
            print("No saved model found. Training new model...")
            return train_model()
    except Exception as e:
        print(f"Error loading model: {str(e)}")
        return train_model()

@app.route('/api/predict', methods=['POST'])
def predict():
    """Predict diabetes risk"""
    try:
        data = request.json
        
        # Calculate BMI from weight and height
        bmi = calculate_bmi(float(data['weight']), float(data['height']))
        
        # Determine family history
        has_family_history = 'Yes' if data['familyHistory'] != 'None' else 'No'
        
        # Determine medical history
        has_medical_history = 'No' if data['medicalHistory'].lower() in ['no', 'none', 'na'] else 'Yes'
        
        # Prepare input data
        input_data = {
            'Age (in years)': int(data['age']),
            'Gender': data['gender'],
            'Has_Family_History': has_family_history,
            'Frequency of junk food consumed': data['junkFood'],
            'Frequency of Exercise': data['exercise'],
            'Smoke/Drugs/Alcohol': data['smoking'],
            'Average sleep hours': data['sleep'],
            'BMI': bmi,
            'Has_Medical_History': has_medical_history,
            'How frequent you travel?': data['travel']
        }
        
        # Create DataFrame
        input_df = pd.DataFrame([input_data])
        
        # Encode categorical variables
        for col in input_df.select_dtypes(include=['object']).columns:
            if col in label_encoders:
                le = label_encoders[col]
                try:
                    input_df[col] = le.transform(input_df[col].astype(str))
                except:
                    # If value not seen during training, use most common
                    input_df[col] = 0
        
        # Make prediction
        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0]
        
        # Get diabetes probability
        diabetes_prob = probability[1] * 100
        
        # Determine risk level
        if diabetes_prob >= 70:
            risk_level = 'High'
        elif diabetes_prob >= 40:
            risk_level = 'Moderate'
        else:
            risk_level = 'Low'
        
        # Generate message
        if prediction == 1:
            message = (
                f"Based on your responses, our analysis indicates a {diabetes_prob:.1f}% "
                f"probability of diabetes risk ({risk_level} risk level). "
                "We strongly recommend consulting with a healthcare professional for "
                "proper testing, evaluation, and guidance."
            )
        else:
            message = (
                f"Based on your responses, our analysis indicates a {diabetes_prob:.1f}% "
                f"probability of diabetes risk ({risk_level} risk level). "
                "While your current risk appears lower, maintaining a healthy lifestyle "
                "with regular exercise, balanced diet, and routine health check-ups "
                "remains important for prevention."
            )
        
        return jsonify({
            'isDiabetic': bool(prediction),
            'probability': round(diabetes_prob, 1),
            'riskLevel': risk_level,
            'message': message,
            'bmi': round(bmi, 1)
        }), 200
        
    except Exception as e:
        print(f"Prediction error: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'error': 'Prediction failed',
            'details': str(e)
        }), 500

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None
    }), 200

@app.route('/api/retrain', methods=['POST'])
def retrain():
    """Retrain the model"""
    try:
        success = train_model()
        if success:
            return jsonify({'message': 'Model retrained successfully'}), 200
        else:
            return jsonify({'error': 'Training failed'}), 500
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("=" * 50)
    print("Starting Diabetes Prediction API")
    print("=" * 50)
    
    # Load or train model
    load_model()
    
    print("\nAPI is ready!")
    print("Access at: http://localhost:5000")
    print("=" * 50)
    
    # Run Flask app
    app.run(debug=True, host='0.0.0.0', port=5000)
