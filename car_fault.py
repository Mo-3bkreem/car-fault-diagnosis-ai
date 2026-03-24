from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import pandas as pd
import json, re, os

# ===================== CONFIG =====================
DATA_PATH = "car_fault_detect.json"
FAULT_COLUMN = "diagnosis_steps"
SYMPTOM_COLUMN = "symptoms"

# ===================== LOAD DATA =====================
def load_json_file(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def json_to_dataframe(data):
    if isinstance(data, list):
        return pd.DataFrame(data)
    elif isinstance(data, dict):
        for _, value in data.items():
            if isinstance(value, list):
                return pd.DataFrame(value)
        return pd.DataFrame([data])
    else:
        raise ValueError("JSON format not supported")

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# ===================== SYMPTOMS & FAULT MAP =====================
def build_symptom_dictionary_from_df(df, symptom_column):
    symptom_dict = {}
    for item in df[symptom_column].dropna():
        if isinstance(item, list):
            for symptom in item:
                clean = preprocess_text(symptom)
                key = clean.replace(" ", "_")
                symptom_dict[key] = [clean]
        elif isinstance(item, str):
            clean = preprocess_text(item)
            key = clean.replace(" ", "_")
            symptom_dict[key] = [clean]
    return symptom_dict

def extract_symptoms(user_text, symptom_dict):
    detected = []
    clean_text = preprocess_text(user_text)
    for symptom, keywords in symptom_dict.items():
        for kw in keywords:
            if kw in clean_text:
                detected.append(symptom)
                break
    return list(set(detected))

def build_fault_symptom_map(df, fault_column, symptom_column):
    fault_map = {}
    for _, row in df.iterrows():
        faults = row[fault_column]
        symptoms = row[symptom_column]
        if not isinstance(faults, list) or not faults: continue
        if not isinstance(symptoms, list) or not symptoms: continue
        fault_texts = []
        for f in faults:
            if isinstance(f, dict):
                for v in f.values():
                    if isinstance(v, str):
                        fault_texts.append(v)
                    elif isinstance(v, list):
                        for item in v:
                            if isinstance(item, str):
                                fault_texts.append(item)
        if not fault_texts: continue
        for f_text in fault_texts:
            fault_map[f_text] = [preprocess_text(s) for s in symptoms]
    return fault_map

def calculate_fault_scores(detected_symptoms, fault_map):
    scores = {}
    for fault, symptoms in fault_map.items():
        score = 0
        for s in detected_symptoms:
            if s.replace("_"," ") in symptoms:
                score += 1
        if score>0:
            scores[fault] = score
    return scores

def rank_faults(scores):
    return sorted(scores.items(), key=lambda x:x[1], reverse=True)

# ===================== LOAD DATA =====================
raw_data = load_json_file(DATA_PATH)
df = json_to_dataframe(raw_data)
symptom_dict = build_symptom_dictionary_from_df(df, SYMPTOM_COLUMN)
fault_map = build_fault_symptom_map(df, FAULT_COLUMN, SYMPTOM_COLUMN)

# ===================== FASTAPI APP =====================
app = FastAPI(title="Car Fault Diagnosis System")
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# ===================== ROUTES =====================
@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request, "result": None})

@app.post("/", response_class=HTMLResponse)
def diagnose(request: Request, user_text: str = Form(...)):
    detected = extract_symptoms(user_text, symptom_dict)
    scores = calculate_fault_scores(detected, fault_map)
    ranked = rank_faults(scores)
    if ranked:
        best_fault, best_score = ranked[0]
        result = {
            "predicted_fault": best_fault,
            "matched_symptoms": [s.replace("_"," ") for s in detected],
            "score": best_score
        }
    else:
        result = {"predicted_fault": "No fault detected", "matched_symptoms": [], "score": 0}
    return templates.TemplateResponse("index.html", {"request": request, "result": result})
