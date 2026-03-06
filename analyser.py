import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
import pandas as pd
import json
from dotenv import load_dotenv

load_dotenv()

def get_analysis_workflow(df, table_name):
    """
    Uses LangChain to identify key metrics and suggest visualizations.
    """
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.1)
    
    # Extract schema information
    columns = df.columns.tolist()
    sample_data = df.head(3).to_dict()
    info = {
        "columns": columns,
        "sample": sample_data,
        "types": df.dtypes.astype(str).to_dict()
    }
    
    prompt_template = """
    You are a professional Data Analyst. Given the following dataset schema and sample data, 
    identify the top 5 key metrics that would be most insightful for a business or user.
    
    Dataset Table Name: {table_name}
    Schema Info: {info}
    
    For each metric, provide:
    1. Name of the metric.
    2. Description/Why it's important.
    3. The SQL query to calculate it from the table '{table_name}'.
    4. The best type of chart to visualize it (e.g., bar, line, pie, scatter).
    5. The columns to use for X and Y axis in the chart.
    
    Return the response ONLY as a JSON array of objects with the following keys:
    "name", "description", "sql_query", "chart_type", "x_axis", "y_axis"
    """
    
    prompt = PromptTemplate(template=prompt_template, input_variables=["table_name", "info"])
    chain = prompt | llm
    
    response = chain.invoke({"table_name": table_name, "info": json.dumps(info)})
    
    # Handle response which is now an AIMessage object
    if hasattr(response, "content"):
        response = response.content
    
    # Strip markdown code blocks if necessary
    if "```json" in response:
        response = response.split("```json")[1].split("```")[0].strip()
    elif "```" in response:
        response = response.split("```")[1].split("```")[0].strip()
        
    try:
        metrics = json.loads(response)
        return metrics
    except Exception as e:
        print(f"Error parsing JSON: {e}")
        return []

def ask_question_about_data(question, df, table_name):
    """
    Converts a natural language question into an SQL query.
    """
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.1)
    
    info = {
        "columns": df.columns.tolist(),
        "types": df.dtypes.astype(str).to_dict()
    }
    
    prompt_template = """
    You are a professional Data Analyst. You have a SQLite table named '{table_name}' with the following schema:
    {info}
    
    The user asked the following question about the data:
    "{question}"
    
    Write a valid SQLite query to answer the user's question.
    Ensure that you only use the columns available in the schema.
    
    Return the response ONLY as a JSON object with the following keys:
    "sql_query": The SQL query
    "explanation": A brief explanation of the result or what the query does
    """
    
    prompt = PromptTemplate(template=prompt_template, input_variables=["table_name", "info", "question"])
    chain = prompt | llm
    
    response = chain.invoke({"table_name": table_name, "info": json.dumps(info), "question": question})
    
    if hasattr(response, "content"):
        response = response.content
        
    if "```json" in response:
        response = response.split("```json")[1].split("```")[0].strip()
    elif "```" in response:
        response = response.split("```")[1].split("```")[0].strip()
        
    try:
        result = json.loads(response)
        return result
    except Exception as e:
        print(f"Error parsing JSON: {e}")
        return None

