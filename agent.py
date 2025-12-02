import os
import cv2
import numpy as np
import random
from tensorflow.keras.models import load_model
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import PromptTemplate
from langchain.schema.output_parser import StrOutputParser
from dotenv import load_dotenv

# Load Env
load_dotenv()
if not os.getenv("GEMINI_API_KEY"):
    # Fallback if using Colab-style secrets locally without .env
    os.environ["GEMINI_API_KEY"] = "YOUR_API_KEY_HERE"
else:
    os.environ["GOOGLE_API_KEY"] = os.getenv("GEMINI_API_KEY")

IMG_SIZE = (224, 224)

class RealTimeVisionAgent:
    def __init__(self, model_path):
        print(f"   Loading AI Model from {model_path}...")
        self.model = load_model(model_path)
        # Ensure these match your folder names alphabetically
        self.labels = {0: 'Foraminal stenosis', 1: 'Spondylolysthesis', 2: 'Vertebral collapse'}

    def analyze(self, image_path):
        img = cv2.imread(image_path)
        if img is None: return "Error processing image."
        
        # Preprocess
        img = cv2.resize(img, IMG_SIZE)
        img_batch = np.expand_dims(img, axis=0) / 255.0
        
        # Predict
        preds = self.model.predict(img_batch, verbose=0)
        class_idx = np.argmax(preds)
        confidence = np.max(preds) * 100
        
        lesion_name = self.labels.get(class_idx, "Unknown")
        return f"Detected {lesion_name} with {confidence:.2f}% confidence."

class DiagnosticLLM:
    def __init__(self):
        # CHANGED: 'gemini-1.5-pro' -> 'gemini-1.5-flash' to fix 404 error
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash", 
            temperature=0.3
        )
        self.prompt = PromptTemplate(
            template="""
            You are an expert Musculoskeletal Radiologist.
            
            PATIENT DATA:
            - Age: {age}
            - Sex: {sex}
            - History: {history}

            AI VISUAL FINDINGS:
            {visual_findings}

            INSTRUCTIONS:
            Write a concise Radiology Report.
            
            ### RADIOLOGY REPORT
            **INDICATION:** {history}
            **FINDINGS:** {visual_findings}
            **IMPRESSION:** [Synthesized clinical impression based on findings]
            **RECOMMENDATIONS:** [Standard medical recommendations for this condition]
            """,
            input_variables=["age", "sex", "history", "visual_findings"]
        )
        self.chain = self.prompt | self.llm | StrOutputParser()

    def generate_report(self, visual_findings, patient):
        return self.chain.invoke({**patient, "visual_findings": visual_findings})

def main():
    model_path = "spinal_lesion_model_v1.keras"
    if not os.path.exists(model_path):
        print("❌ Model not found. Run train.py first.")
        return

    vision_agent = RealTimeVisionAgent(model_path)
    doctor_agent = DiagnosticLLM()

    # Test on the crops we generated
    test_root = "dataset_crops/test"
    if not os.path.exists(test_root): 
        print("❌ Test folder not found.")
        return

    # Pick a random lesion type folder
    lesion_type = random.choice(os.listdir(test_root))
    lesion_path = os.path.join(test_root, lesion_type)
    
    # Ensure it's a directory
    if not os.path.isdir(lesion_path): return

    # Pick a random image
    img_file = random.choice(os.listdir(lesion_path))
    img_path = os.path.join(lesion_path, img_file)

    print("="*60)
    print(f"🏥 NEW CASE ARRIVED")
    print(f"📁 Source: {lesion_type}/{img_file}")
    
    # 1. Vision Agent
    print("👁️  Vision Agent analyzing scan...")
    findings = vision_agent.analyze(img_path)
    print(f"   -> Result: {findings}")

    # 2. Doctor Agent
    patient = {
        "age": random.randint(40, 85),
        "sex": random.choice(["Male", "Female"]),
        "history": "Chronic lower back pain"
    }

    print("🧠 Doctor Agent generating report...")
    try:
        report = doctor_agent.generate_report(findings, patient)
        print("\n" + report)
    except Exception as e:
        print(f"❌ Error generating report: {e}")

if __name__ == "__main__":
    main()