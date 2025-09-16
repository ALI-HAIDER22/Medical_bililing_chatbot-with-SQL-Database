from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn
import logging
import os
import time
from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.sql import func
from sqlalchemy.orm import Session
from create_memory import Patient

# Import your existing code components
from connect_memory import route_query

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

# Make sure required API keys are available
required_keys = ["GROQ_API_KEY", "HF_TOKEN"]
for key in required_keys:
    if not os.getenv(key):
        logger.warning(f"Environment variable {key} is not set!")

# Create FastAPI app
app = FastAPI(
    title="Medical Billing Chatbot API",
    description="API for answering healthcare data queries using LangChain and Groq",
    version="1.0.0"
)

# Add CORS middleware to allow requests from Streamlit
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify your Streamlit app's URL instead of "*"
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Define request model
class QueryRequest(BaseModel):
    query: str

# Define response model
class QueryResponse(BaseModel):
    response: str
    processing_time: float

@app.get("/")
async def root():
    """Health check endpoint."""
    return {"status": "healthy", "message": "Medical Billing Chatbot API is running"}

@app.post("/query", response_model=QueryResponse)
async def process_query(request: QueryRequest):
    """
    Process a natural language query about healthcare data.

    The system will automatically route the query to either:
    - A RAG (Retrieval Augmented Generation) system for simple lookups
    - A Pandas agent for queries requiring computation
    """
    start_time = time.time()
    query = request.query.strip()

    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    try:
        logger.info(f"Processing query: {query}")

        # Use your existing route_query function to process the query
        result = route_query(query)

        processing_time = time.time() - start_time
        logger.info(f"Query processed in {processing_time:.2f} seconds")

        return QueryResponse(
            response=result,
            processing_time=processing_time
        )

    except Exception as e:
        logger.error(f"Error processing query: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Error processing your query: {str(e)}"
        )

# Additional endpoints could be added here for dataset statistics, etc.

@app.get("/dataset/stats")
async def get_dataset_stats():
    """Get basic statistics about the healthcare dataset from SQLite database."""
    try:
        # Create an engine and session
        engine = create_engine("sqlite:///./mydatabase.db")
        session = Session(engine)

        # Calculate statistics using SQLAlchemy
        total_patients = session.query(Patient).count()
        hospitals = session.query(Patient.hospital).distinct().count()
        average_billing = session.query(func.avg(Patient.billing_amount)).scalar()
        most_common_condition = session.query(Patient.medical_condition).group_by(Patient.medical_condition).order_by(func.count(Patient.medical_condition).desc()).first()[0]
        admission_types = session.query(Patient.admission_type, func.count(Patient.admission_type)).group_by(Patient.admission_type).all()
        gender_distribution = session.query(Patient.gender, func.count(Patient.gender)).group_by(Patient.gender).all()

        # Convert the results to a dictionary
        stats = {
            "total_patients": total_patients,
            "hospitals": hospitals,
            "average_billing": float(average_billing) if average_billing else 0.0,
            "most_common_condition": most_common_condition,
            "admission_types": dict(admission_types),
            "gender_distribution": dict(gender_distribution)
        }

        session.close() # close session.
        return stats
    except Exception as e:
        logger.error(f"Error getting dataset stats: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Error retrieving dataset statistics: {str(e)}"
        )

if __name__ == "__main__":
    # Run the FastAPI app using Uvicorn
    uvicorn.run(
        "backend:app",
        host="127.0.0.1",
        port=8000,
        reload=True  # Set to False in production
    )