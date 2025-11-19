# train_model.py
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib

# Realistic symptom-disease dataset (expandable)
data = {
    'symptoms': [
        'fever, cough, fatigue',
        'fever, sore throat, headache',
        'cough, shortness of breath, chest pain',
        'abdominal pain, nausea, vomiting',
        'headache, dizziness, blurred vision',
        'joint pain, rash, fatigue',
        'fever, chills, muscle aches',
        'diarrhea, dehydration, abdominal cramps',
        'chest pain, palpitations, sweating',
        'back pain, numbness, weakness',
        'fever, headache, stiff neck',
        'itchy eyes, runny nose, sneezing',
        'fatigue, weight gain, cold intolerance',
        'thirst, frequent urination, weight loss',
        'cough, fever, night sweats',
    ],
    'disease': [
        'Influenza',
        'Common Cold',
        'Pneumonia',
        'Gastroenteritis',
        'Hypertension',
        'Lupus',
        'Malaria',
        'Food Poisoning',
        'Heart Attack',
        'Spinal Cord Injury',
        'Meningitis',
        'Allergic Rhinitis',
        'Hypothyroidism',
        'Diabetes',
        'Tuberculosis'
    ]
}

df = pd.DataFrame(data)

# Create symptom binary matrix
all_symptoms = set()
for s in df['symptoms']:
    all_symptoms.update([x.strip().lower() for x in s.split(',')])
symptom_columns = sorted(list(all_symptoms))

for symptom in symptom_columns:
    df[symptom] = df['symptoms'].apply(lambda x: 1 if symptom in [s.strip().lower() for s in x.split(',')] else 0)

# Encode diseases
le = LabelEncoder()
df['disease_encoded'] = le.fit_transform(df['disease'])

# Train model
X = df[symptom_columns]
y = df['disease_encoded']
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

# Save
joblib.dump(model, 'disease_model.pkl')
joblib.dump(le, 'label_encoder.pkl')
joblib.dump(symptom_columns, 'symptom_list.pkl')

print("✅ Offline model trained and saved!")
print(f"✅ Symptoms: {len(symptom_columns)} | Diseases: {len(le.classes_)}")
print("📁 Files created: disease_model.pkl, label_encoder.pkl, symptom_list.pkl")