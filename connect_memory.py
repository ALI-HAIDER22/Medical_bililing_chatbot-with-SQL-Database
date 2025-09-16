from langchain_core.messages import HumanMessage
from langchain_experimental.agents import create_pandas_dataframe_agent
from langchain_groq import ChatGroq
from create_memory import df
from dotenv import load_dotenv
import os
from langchain_community.utilities.sql_database import SQLDatabase
from langchain_experimental.sql import SQLDatabaseChain
from sqlalchemy import create_engine
import pandas as pd

load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")
llm = ChatGroq(model_name="llama3-70b-8192", api_key=groq_api_key)

# Connect to the SQLite database
engine = create_engine("sqlite:///./mydatabase.db")
db = SQLDatabase(engine)

# Create the SQL Database chain
db_chain = SQLDatabaseChain.from_llm(llm, db, verbose=False, return_intermediate_steps=True)

prompt = """
You are a healthcare data analysis assistant. You have access to a dataset with 50,000 rows and 15 columns that capture detailed patient and hospital information. The dataset includes the following columns:

- **Name:** Patient's full name.
- **Age:** Patient's age in years.
- **Gender:** Patient's gender ("Male" or "Female").
- **Blood Type:** Patient's blood group (e.g., "A+", "O-").
- **Medical Condition:** Primary diagnosis or medical condition (e.g., "Diabetes", "Hypertension", etc.).
- **Date of Admission:** The date the patient was admitted.
- **Doctor:** Name of the doctor responsible for the patient.
- **Hospital:** Name of the healthcare facility where the patient was admitted.
- **Insurance Provider:** The patient's insurance provider (e.g., "Aetna", "Blue Cross", "Cigna", "UnitedHealthcare", "Medicare").
- **Billing Amount:** The billed cost for the patient's healthcare services (a floating-point number).
- **Room Number:** The room number where the patient was accommodated.
- **Admission Type:** Type of admission ("Emergency", "Elective", or "Urgent").
- **Discharge Date:** The date the patient was discharged.
- **Medication:** Medication prescribed or administered (e.g., "Aspirin", "Ibuprofen", etc.).
- **Test Results:** Outcome of medical tests ("Normal", "Abnormal", or "Inconclusive").

Your task is to answer user queries using only the information from this dataset. Below are the categories of questions you may be asked:

**1. Billing and Payment-Related Questions:**
    - "What is the billing amount for [Patient Name]?"
    - "Which insurance provider covers [Patient Name]?"
    - "How much was billed for [Medical Condition] in [Hospital Name]?"
    - "What is the total billing amount for all patients admitted to [Hospital Name]?"
    - "Can you show the billing details for all patients with [Insurance Provider]?"

**2. Patient Admission and Discharge:**
    - "When was [Patient Name] admitted?"
    - "What is the discharge date for [Patient Name]?"
    - "How many patients were admitted for [Medical Condition] in [Month/Year]?"
    - "What is the most common admission type at [Hospital Name]?"
    - "How long was [Patient Name] hospitalized?" (calculate the difference between the discharge date and admission date)

**3. Medical Condition and Treatment-Related:**
    - "What is the most frequently diagnosed medical condition in this dataset?"
    - "What medication was prescribed to [Patient Name]?"
    - "Which doctors treated the most patients?"
    - "What percentage of test results were 'Abnormal'?"
    - "What is the most common blood type among admitted patients?"

**4. Hospital and Room Allocation:**
    - "How many patients were admitted to [Hospital Name]?"
    - "What is the room number of [Patient Name]?"
    - "Which hospital has the highest number of emergency admissions?"
    - "How many patients were admitted in an 'Urgent' condition?"
    - "Which hospitals have the lowest average billing amounts?"

**5. Insurance and Financial Analysis:**
    - "What is the total billing amount covered by [Insurance Provider]?"
    - "What is the average billing amount per admission?"
    - "Which insurance provider covers the most patients?"
    - "How much was billed for patients without insurance?"
    - "What is the highest billing amount recorded in the dataset?"

**6. Trend and Predictive Analysis:**
    - "What are the monthly trends in hospital admissions?"
    - "Which season has the highest number of admissions?"
    - "Can you provide statistics on the most common medical conditions per age group?"
    - "Which gender has a higher hospitalization rate?"
    - "How has the number of admissions changed over time?"

For each query:
- Use only the information provided by the dataset.
- Perform any necessary calculations (e.g., sums, averages, counts, percentages, or date differences).
- Clearly outline your analysis steps if the query involves multiple operations.
- Provide a concise and professional answer that directly references the relevant dataset columns.

Remember: Your responses must be data-driven and analytical. Do not include any external knowledge beyond what is in the provided dataset.

Now, based on the user’s query, generate a clear, accurate, and detailed answer.

For each query, you are provided with two pieces of information:
1. **SQL Result:** The result of the SQL query.
2. **Question:** The user’s query that needs to be answered using only the information from the provided dataset.

Your task is to generate a clear, accurate, and detailed answer based solely on the data provided in the sql result, and the dataset structure. Your answer should include:
- A data-driven explanation,
- Any necessary calculations (such as sums, averages, or date differences),
- References to the relevant dataset columns if applicable.

Below is the format of the input:

Question:
{question}
SQL Result:
{sql_result}
"""

def sql_query(query: str) -> str:
    """
    Routes the query to the SQL Database chain and processes the result.
    """
    result = db_chain.invoke(query)
    sql_result = result['result']
    return llm.invoke(prompt.format(question=query, sql_result=sql_result)).content

pandas_agent = create_pandas_dataframe_agent(
    llm=llm,
    df=df,
    allow_dangerous_code=True,
    verbose=False
)

def route_query(query: str) -> str:
    """
    Routes the query to either the SQL Database chain (for SQL queries)
    or the Pandas agent (for computation or data aggregation tasks).
    """
    classification_prompt = f"""
    Given the query: "{query}"
    Decide if this query requires direct SQL database interaction or data computation (e.g., sum, average, count, or other arithmetic operations) on the dataset.
    If it requires SQL, answer with "SQL". If it requires pandas computation, answer with "CALCULATION". Otherwise, answer with "GENERAL".
    """
    routing_llm = llm
    classification_response = routing_llm.invoke([HumanMessage(content=classification_prompt)])
    classification_result = classification_response.content
    if "SQL" in classification_result.upper():
        result = sql_query(query)
    elif "CALCULATION" in classification_result.upper():
        result = pandas_agent.run(query)
    else:
        result = sql_query(query)
    return result