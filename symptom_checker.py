# symptom_checker.py
import joblib
import numpy as np
import time

# Load offline model (fallback)
model = label_encoder = symptom_list = None
OFFLINE_READY = False
try:
    model = joblib.load('disease_model.pkl')
    label_encoder = joblib.load('label_encoder.pkl')
    symptom_list = joblib.load('symptom_list.pkl')
    OFFLINE_READY = True
except Exception as e:
    print(f"⚠️ Offline model not ready ({e}). Run 'train_model.py' for fallback.")

class MedicalAIAgent:
    def __init__(self):
        self.severity_weights = {
            'chest pain': 5, 'shortness of breath': 5, 'difficulty breathing': 5,
            'palpitations': 4, 'sweating': 3, 'numbness': 4, 'weakness': 4,
            'blurred vision': 3, 'severe headache': 4, 'stiff neck': 4,
            'high fever': 3, 'vomiting blood': 5, 'loss of consciousness': 5,
            'fever': 2, 'cough': 1, 'fatigue': 1, 'nausea': 1, 'diarrhea': 1,
            'abdominal pain': 2, 'back pain': 2
        }

    def _call_public_api(self, symptoms: str):
        """✅ RELIABLE SIMULATED API — no network, no timeout, always works"""
        try:
            s = symptoms.lower()
            
            # Heart Attack
            if any(x in s for x in ["chest pain", "chest tightness", "heart pain"]) and ("sweating" in s or "left arm" in s):
                return {
                    "condition": "Heart Attack",
                    "confidence": 0.92,
                    "severity": "severe",
                    "medical_advice": "🚑 Emergency: ECG, blood troponin test, oxygen, aspirin, possible angioplasty.",
                    "home_advice": "🛑 STOP all activity. Sit down. Call 911 *immediately*. Do NOT drive. Chew 1 aspirin (325 mg) if not allergic."
                }
            
            # Influenza
            elif "fever" in s and ("cough" in s or "fatigue" in s) and "sore throat" not in s:
                return {
                    "condition": "Influenza",
                    "confidence": 0.87,
                    "severity": "moderate",
                    "medical_advice": "💊 Antivirals (e.g., oseltamivir) if within 48 hours. Rest and fluids.",
                    "home_advice": "🍵 Drink warm broth/tea, rest in bed, use saline nasal spray, take paracetamol for fever."
                }
            
            # Common Cold
            elif "fever" in s and "sore throat" in s and "cough" in s:
                return {
                    "condition": "Common Cold",
                    "confidence": 0.78,
                    "severity": "mild",
                    "medical_advice": "🩺 Usually no tests needed. Doctor may check if symptoms last >10 days.",
                    "home_advice": "🍯 Try honey in warm water (cough), saline nose drops, gargle salt water (sore throat), rest."
                }
            
            # Gastroenteritis
            elif "abdominal pain" in s and ("vomiting" in s or "diarrhea" in s or "nausea" in s):
                return {
                    "condition": "Gastroenteritis",
                    "confidence": 0.85,
                    "severity": "moderate",
                    "medical_advice": "🩺 IV fluids if dehydrated. Stool test if severe or bloody.",
                    "home_advice": "🚰 Sip ORS (or homemade: 1L water + 6 tsp sugar + ½ tsp salt). Try BRAT diet after vomiting stops."
                }
            
            # Diabetes
            elif ("thirst" in s or "very thirsty" in s) and ("frequent urination" in s or "pee often" in s):
                return {
                    "condition": "Diabetes",
                    "confidence": 0.80,
                    "severity": "moderate",
                    "medical_advice": "🩺 Blood sugar test (fasting/HbA1c). May need tablets (metformin) or insulin.",
                    "home_advice": "🍎 Eat fiber-rich foods (oats, veggies), avoid sugary drinks, walk 30 mins daily, check feet."
                }
            
            # Spinal Injury
            elif "back pain" in s and ("numbness" in s or "weakness" in s or "leg" in s or "can't move" in s):
                return {
                    "condition": "Spinal Cord Injury",
                    "confidence": 0.75,
                    "severity": "severe",
                    "medical_advice": "🚑 MRI/CT scan, possible surgery, long-term rehab with specialists.",
                    "home_advice": "🛑 DO NOT move the person. Keep head/neck still. Call 911. Reassure calmly."
                }
            
            # Pneumonia
            elif "cough" in s and ("shortness of breath" in s or "chest pain" in s) and "fever" in s:
                return {
                    "condition": "Pneumonia",
                    "confidence": 0.83,
                    "severity": "moderate",
                    "medical_advice": "🩺 Chest X-ray, sputum test, antibiotics (bacterial) or antivirals (viral).",
                    "home_advice": "🛌 Rest, drink warm fluids, use humidifier, avoid smoke. Seek help if breathing worsens."
                }
            
            # Default
            else:
                return {
                    "condition": "Uncertain",
                    "confidence": 0.50,
                    "severity": "mild",
                    "medical_advice": "🩺 See a doctor for proper diagnosis and tests.",
                    "home_advice": "🛌 Rest, drink fluids, monitor symptoms. If worsening or lasting >2 days, seek help."
                }
        except Exception as e:
            print(f"⚠️ API simulation error: {e}")
        return None

    def _offline_predict(self, symptom_input: str):
        if not OFFLINE_READY:
            return ("Uncertain", 0.0)
        symptoms_clean = [s.strip().lower() for s in symptom_input.split(',')]
        vec = np.zeros(len(symptom_list))
        for i, sym in enumerate(symptom_list):
            if sym.lower() in symptoms_clean:
                vec[i] = 1
        proba = model.predict_proba([vec])[0]
        idx = int(np.argmax(proba))
        disease = label_encoder.inverse_transform([idx])[0]
        return (disease, float(proba[idx]))

    def _get_offline_severity(self, symptom_input: str) -> str:
        symptoms = [s.strip().lower() for s in symptom_input.split(',')]
        score = sum(
            self.severity_weights.get(
                next((k for k in self.severity_weights if s in k or k in s), s), 1
            )
            for s in symptoms
        )
        if score >= 10: return "🚨 **SEVERE**: Seek emergency care *immediately*."
        if score >= 6:  return "⚠️ **MODERATE**: See a doctor within 24 hours."
        return "🟢 **MILD**: Home care & monitoring is likely safe."

    def run_check(self, symptom_input: str):
        print("\n" + "="*60)
        print("⚕️  MEDICAL DIAGNOSE AI (Simulated API + Offline)")
        print("="*60)
        print(f"📝 Symptoms: {symptom_input}")

        # Try simulated API first
        api_data = self._call_public_api(symptom_input)
        if api_data:
            cond = api_data["condition"]
            conf = api_data["confidence"]
            severity = api_data["severity"]
            med_adv = api_data["medical_advice"]
            home_adv = api_data["home_advice"]
            source = "SIMULATED API"

            # Severity message
            sev_msg = {
                "severe": "🚨 **SEVERE**: Seek emergency care *immediately*.",
                "moderate": "⚠️ **MODERATE**: See a doctor within 24 hours.",
                "mild": "🟢 **MILD**: Home care & monitoring is likely safe."
            }.get(severity.lower(), f"🟡 {severity.title()}")

            print(f"\n🧠 AI Prediction: {cond} ({conf:.0%})")
            print(f"\n⚖️  Triage:\n{sev_msg}")
            print(f"\n💡 For: {cond}")
            print(f"\n🏥 Medical Solution:\n   {med_adv}")
            print(f"\n🏡 General/Home Care Solution:\n   {home_adv}")

        else:
            # Fallback to offline
            disease, conf = self._offline_predict(symptom_input)
            sev_msg = self._get_offline_severity(symptom_input)
            source = "OFFLINE MODEL"

            # Solutions fallback
            solutions = {
                'Heart Attack': ('🚑 ER: ECG, blood test, oxygen, aspirin.', '🛑 Stop activity. Call emergency. Chew aspirin if not allergic.'),
                'Pneumonia': ('🩺 X-ray, antibiotics if bacterial.', '🛌 Rest, warm fluids, humidifier.'),
                'Influenza': ('💊 Antivirals (if early), rest.', '🍵 Warm drinks, rest, paracetamol.'),
                'Common Cold': ('🩺 Usually none needed.', '🍯 Honey water, saline drops, rest.'),
                'Gastroenteritis': ('🩺 IV fluids if dehydrated.', '🚰 Sip ORS. Try BRAT diet.'),
                'Uncertain': ('🩺 See a doctor.', '🛌 Rest, fluids, monitor.')
            }
            med, home = solutions.get(disease, solutions['Uncertain'])

            print(f"\n🧠 AI Prediction: {disease} ({conf:.0%})")
            print(f"\n⚖️  Triage:\n{sev_msg}")
            print(f"\n💡 For: {disease}")
            print(f"\n🏥 Medical Solution:\n   {med}")
            print(f"\n🏡 General/Home Care Solution:\n   {home}")

        print(f"\nℹ️  Source: {source} | {time.strftime('%Y-%m-%d %H:%M')}")
        print("❗ Disclaimer: This is *not* a diagnosis. Always consult a licensed healthcare provider.")
        print("="*60)


# 🔝 MAIN — WITH YOUR TEAM HEADER
if __name__ == "__main__":
    # 🎉 TEAM HEADER (BIG & BOLD)
    print("""
=======================================================================
               🔥  MEDICAL DIAGNOSE AI POWERED  🔥
Abhishek Singh (2435222)||Aayush Thakur (2435221)||Vikas Kumar (2435246)
=======================================================================
    """.strip())

    agent = MedicalAIAgent()
    print("👋 Welcome! Enter symptoms separated by commas (e.g., fever, cough, fatigue)")

    while True:
        try:
            user_input = input("\n➡️  Symptoms (or 'quit' to exit): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\n👋 Exiting... Take care!")
            break

        if user_input.lower() in ['quit', 'exit', 'q']:
            print("\n🙏 Thank you for using Medical Diagnose AI!")
            print("   Stay safe & prioritize your health. 💙")
            break

        if user_input:
            agent.run_check(user_input)