# Car Fault Diagnosis AI

##  Overview
An NLP-based system that analyzes user-reported symptoms to identify and rank potential car faults using a structured dataset and rule-based scoring.

##  Features
- Symptom extraction from natural language input  
- Rule-based fault ranking system  
- Structured dataset mapping symptoms to faults  
- Modular and extensible architecture  

##  Tech Stack
- Python  
- FastAPI  
- NLP techniques  
- JSON / Data processing  

##  Project Structure
- car_fault.py → Core logic for fault detection  
- car_fault_detect.ipynb → Experimentation and analysis  
- car_fault_detect.json → Dataset mapping symptoms to faults  
- car fault api.html → Frontend/API interface  

##  How to Run
```bash
pip install -r requirements.txt
uvicorn main:app --reloadة
