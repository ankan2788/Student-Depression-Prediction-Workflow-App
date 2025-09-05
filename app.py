from pydantic import BaseModel,Field,computed_field 
from fastapi import FastAPI 
from fastapi.responses import JSONResponse
from typing import Annotated
import pandas 
import numpy 
import pickle


app=FastAPI()

with open("model/pipeline_alpha.pkl", "rb") as f:
    model = pickle.load(f)




columns=['Gender',
 'Age',
 'City_tier',
 'Profession',
 'Academic_Pressure',
 'Work_Pressure',
 'CGPA',
 'Study_Satisfaction',
 'Job_Satisfaction',
 'Sleep_Duration',
 'Dietary_Habits',
 'Degree',
 'Suicidal_Thoughts',
 'Work_Hours',
 'Financial_Stress',
 'Family_History']

tier1_cities = [
    "Delhi",
    "Mumbai",
    "Kolkata",
    "Chennai",
    "Bangalore",
    "Hyderabad",
    "Pune",
    "Ahmedabad"
]
tier2_cities = [
    "Agra", "Ajmer", "Aligarh", "Amravati", "Amritsar", "Asansol", "Aurangabad",
    "Bareilly", "Belgaum", "Bhavnagar", "Bhiwandi", "Bhopal", "Bhubaneswar", "Bikaner",
    "Bilaspur", "Bokaro Steel City", "Chandigarh", "Coimbatore", "Cuttack",
    "Dehradun", "Dhanbad", "Durg-Bhilai", "Durgapur",
    "Erode", "Faridabad", "Firozabad", "Ghaziabad", "Gorakhpur", "Guntur", "Guwahati",
    "Gwalior", "Hubli–Dharwad", "Indore", "Jabalpur", "Jaipur", "Jalandhar",
    "Jammu", "Jamnagar", "Jamshedpur", "Jhansi", "Jodhpur",
    "Kakinada", "Kannur", "Kanpur", "Kochi", "Kolhapur", "Kollam",
    "Kozhikode", "Lucknow", "Ludhiana", "Madurai", "Mangalore", "Mathura",
    "Meerut", "Moradabad", "Mysore", "Nagpur", "Nanded", "Nashik", "Nellore",
    "Noida", "Patna", "Pondicherry", "Prayagraj", "Raipur", "Rajahmundry", "Rajkot",
    "Ranchi", "Rourkela", "Salem", "Sangli", "Siliguri", "Solapur", "Srinagar",
    "Surat", "Thiruvananthapuram", "Thrissur", "Tiruchirappalli", "Tirunelveli",
    "Tiruppur", "Ujjain", "Vadodara", "Varanasi", "Vasai-Virar", "Vijayawada",
    "Visakhapatnam", "Warangal"
]


class student(BaseModel):
    
    Gender:Annotated[str,Field(description='Enter users gender')]     
    Age:Annotated[int,Field(gt=0,lt=120,description='are of the user')]
    City:Annotated[str,Field(description='living city of the user')]
    Profession:Annotated[str,Field(description='profession of the user')]
    Academic_Pressure:Annotated[float,Field(description='rate academic pressure in the scale of 1 to 10')]
    Work_Pressure:Annotated[float,Field(gt=-1)] 
    CGPA:Annotated[float,Field(description='cgpa of the user ')]
    Study_Satisfaction:Annotated[float,Field(gt=-1.0,lt=11.0, description='satisfaction level about there study in 0 to 10 scale')]
    Job_Satisfaction:Annotated[float,Field(gt=-1,description='job satisfaction level of user')]
    Sleep_Duration:Annotated[str,Field(description='slipping hours of the user')]
    Dietary_Habits:Annotated[str,Field(description='description about users dietry system')]
    Degree:Annotated[str,Field(description='degree of the user')]
    Suicidal_Thoughts:Annotated[str,Field(description="did the user ever has any suicidal thoughts ?")] 
    Work_Hours:Annotated[float,Field(description='working hours of user')]
    Financial_Stress:Annotated[float,Field(description='finaantial condition of user')]
    Family_History:Annotated[str,Field(description='did the user have any family history of depression')]

    @computed_field 
    @property  
    def City_tier(self)->str:
        if self.City in tier1_cities:
           return 'tier1' 
        if self.City in tier2_cities:
           return 'tier2'
        
        return 'tier3' 
            
   
                                  
@app.get('/')
def welcome():
    return 'welcome to myapp' 


@app.post('/predict')
def predict_depression_result(data:student):
    df=pandas.DataFrame([data.dict()],columns=columns)
    print(df)
    y_pred=model.predict(df)
    return JSONResponse({'prediction': int(y_pred[0])})
    
    
    