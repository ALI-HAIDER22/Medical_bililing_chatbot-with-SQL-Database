import pandas as pd
from sqlalchemy import create_engine, Column, Integer, String, Date, Float
from sqlalchemy.orm import sessionmaker, declarative_base
from datetime import datetime
# 1) Read your CSV
df = pd.read_csv(
    r"D:\VS Code\Medical Billing Chatbot with SQL Database\data\healthcare_dataset.csv"
)

# 2) Set up SQLite engine & session factory
engine = create_engine("sqlite:///./mydatabase.db", echo=True)
SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    expire_on_commit=False
)

Base = declarative_base()

# 3) Define your ORM model (use snake_case)
class Patient(Base):
    __tablename__ = "patients"
    patient_id         = Column(Integer, primary_key=True, index=True)
    name               = Column(String)
    age                = Column(Integer)
    gender             = Column(String)
    medical_condition  = Column(String)
    admission_date     = Column(Date)
    discharge_date     = Column(Date)
    hospital           = Column(String)
    admission_type     = Column(String)
    insurance_provider = Column(String)
    billing_amount     = Column(Float)
    medication         = Column(String)
    blood_type         = Column(String)
    doctor             = Column(String)
    room_number        = Column(Integer)
    test_results       = Column(String)

# 4) Create the table
Base.metadata.create_all(bind=engine)

# 5) Populate function, with proper date parsing
def populate_database(dataframe):
    session = SessionLocal()
    try:
        for _, row in dataframe.iterrows():
            # parse the dates from strings to Python date objects
            admission = datetime.strptime(
                row["Date of Admission"], "%Y-%m-%d"
            ).date()
            discharge = datetime.strptime(
                row["Discharge Date"], "%Y-%m-%d"
            ).date()

            patient = Patient(
                name=row["Name"],
                age=row["Age"],
                gender=row["Gender"],
                medical_condition=row["Medical Condition"],
                admission_date=admission,
                discharge_date=discharge,
                hospital=row["Hospital"],
                admission_type=row["Admission Type"],
                insurance_provider=row["Insurance Provider"],
                billing_amount=row["Billing Amount"],
                medication=row["Medication"],
                blood_type=row["Blood Type"],
                doctor=row["Doctor"],
                room_number=row["Room Number"],
                test_results=row["Test Results"],
            )
            session.add(patient)

        session.commit()
        print("✅ Database populated successfully.")
    except Exception as e:
        session.rollback()
        print(f"❌ Error populating database: {e}")
    finally:
        session.close()

# 6) Guarded script entrypoint
if __name__ == "__main__":
    populate_database(df)
