import pandas as pd
from sqlalchemy import create_engine
import os

def ingest_data(file_path, db_path="local_data.db"):
    """
    Ingests CSV or Excel data into a local SQLite database.
    Returns the table name and the engine.
    """
    engine = create_engine(f"sqlite:///{db_path}")
    
    # Determine file type and read
    if file_path.endswith('.csv'):
        df = pd.read_csv(file_path)
    elif file_path.endswith(('.xlsx', '.xls')):
        df = pd.read_excel(file_path)
    else:
        raise ValueError("Unsupported file format. Please upload CSV or Excel.")

    # Clean column names (replace spaces with underscores, remove special chars)
    df.columns = [c.replace(' ', '_').replace('(', '').replace(')', '').replace('-', '_').lower() for c in df.columns]
    
    # Simple table name based on filename
    table_name = os.path.basename(file_path).split('.')[0].replace(' ', '_').lower()
    
    # Write to SQL
    df.to_sql(table_name, engine, if_exists='replace', index=False)
    
    return table_name, df

def get_query_result(query, db_path="local_data.db"):
    engine = create_engine(f"sqlite:///{db_path}")
    return pd.read_sql(query, engine)
