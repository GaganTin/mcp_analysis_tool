import os
import pandas as pd
import re
import json
from typing import Dict, Any, List
from mcp.server.fastmcp import FastMCP
from dotenv import load_dotenv
from langchain_community.chat_models import AzureChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from utils import AzureBlob
load_dotenv()

AZURE_BLOB_CONNECTOR = AzureBlob(os.getenv('AZURE_BLOB_STORAGE_CONN'))
AZURE_OPENAI_ENDPOINT = os.getenv('AZURE_OPENAI_ENDPOINT')
AZURE_OPENAI_DEPLOYMENT_NAME = os.getenv('AZURE_OPENAI_DEPLOYMENT_NAME')
AZURE_OPENAI_MODEL_NAME = os.getenv('AZURE_OPENAI_MODEL_NAME')
AZURE_OPENAI_KEY = os.getenv('AZURE_OPENAI_KEY')

llm = AzureChatOpenAI(
    deployment_name=AZURE_OPENAI_DEPLOYMENT_NAME,
    model_name=AZURE_OPENAI_MODEL_NAME,
    temperature=0,
    streaming=True,
    openai_api_version="2023-06-01-preview",
    azure_endpoint=AZURE_OPENAI_ENDPOINT,
    api_key=AZURE_OPENAI_KEY
)

# Create MCP server
mcp = FastMCP(
    name="BlobAnalyzer"
)


def analyze_content(content, analysis_type="summary", specific_instruction=""):
    """Analyze content based on the requested analysis type and specific instructions"""
    
    base_prompts = {
        "summary": """
        Analyze the following content and provide a concise summary:
        
        {content}
        
        Provide the output in markdown format with these sections:
        - Summary (2-3 sentences)
        - Key Findings (bulleted list)
        - Recommended Actions (bulleted list)
        """,
        
        "detailed_analysis": """
        Perform a detailed analysis of the following content:
        
        {content}
        
        Provide a comprehensive analysis including:
        - Executive Summary
        - Key Insights and Patterns
        - Data Quality Assessment
        - Actionable Recommendations
        - Potential Risks/Opportunities
        """,
        
        "bullet_points": """
        Extract the most important information from this content and present it as 3-5 bullet points:
        
        {content}
        """,
        
        "data_quality": """
        Analyze the data quality and structure of this content:
        
        {content}
        
        Focus on:
        - Data completeness
        - Data consistency
        - Potential issues
        - Suggestions for improvement
        """,
        
        "specific_query": """
        Based on the following data content, answer this specific question: {specific_instruction}
        
        Data content:
        {content}
        
        Provide a clear, direct answer focusing on the specific question asked.
        If the data doesn't contain the information needed, state what's available instead.
        """
    }
    
    if specific_instruction:
        prompt_template = base_prompts["specific_query"]
    else:
        prompt_template = base_prompts.get(analysis_type, base_prompts["summary"])
    
    prompt = ChatPromptTemplate.from_template(prompt_template)
    chain = prompt | llm | StrOutputParser()
    
    if specific_instruction:
        return chain.invoke({
            "content": content,
            "specific_instruction": specific_instruction
        })
    else:
        return chain.invoke({"content": content})


def parse_natural_language_query(user_input: str) -> Dict[str, Any]:
    """Parse natural language input and determine the appropriate action"""
    
    user_input_lower = user_input.lower()
    
    response = {
        "action": None,
        "container_name": "nova-knows", 
        "blob_name": None,
        "prefix": None,
        "file_extension": None,
        "analysis_type": "specific_query",
        "specific_instruction": user_input,
        "confidence": 0
    }
    
    if any(word in user_input_lower for word in ["summary", "summarize", "overview"]):
        response["analysis_type"] = "summary"
    elif any(word in user_input_lower for word in ["detailed", "comprehensive", "thorough"]):
        response["analysis_type"] = "detailed_analysis"
    elif any(word in user_input_lower for word in ["bullet", "points", "key points"]):
        response["analysis_type"] = "bullet_points"
    
    # specific file patterns
    stock_patterns = ["stock", "equity", "ticker", "ma", "moving average"]
    performance_patterns = ["best", "worst", "top", "bottom", "performance", "performer"]
    
    if any(pattern in user_input_lower for pattern in stock_patterns):
        response["confidence"] += 0.6
        # stock ticker
        ticker_match = re.search(r'(\d{4}\.(HK|SS|SZ|AX|T))', user_input, re.IGNORECASE)
        if ticker_match:
            ticker = ticker_match.group(1).upper()
            response["specific_instruction"] = f"Find information about {ticker} in the data, specifically looking for moving average values"
            response["blob_name"] = "raw_data/daily_price/latest_asia_stock_data_summary.csv"
        
        # technical indicators
        if "ma" in user_input_lower or "moving average" in user_input_lower:
            ma_match = re.search(r'(\d+)\s*(MA|ma|moving average)', user_input)
            if ma_match:
                ma_period = ma_match.group(1)
                ticker_str = ticker if ticker_match else 'the mentioned stock'
                response["specific_instruction"] = f"Find the {ma_period}-period moving average value for {ticker_str}. Look for columns that might contain MA, moving average, or similar technical indicators. Search for the stock ticker {ticker_str} in the data and find its corresponding {ma_period}MA value."
    
    elif any(pattern in user_input_lower for pattern in performance_patterns):
        response["confidence"] += 0.7
        response["blob_name"] = find_latest_metrics_file()
        if "best" in user_input_lower or "top" in user_input_lower:
            response["specific_instruction"] = "Find the stock with the highest performance/metric value. Look for performance-related columns and identify the maximum value."
        elif "worst" in user_input_lower or "bottom" in user_input_lower:
            response["specific_instruction"] = "Find the stock with the lowest performance/metric value. Look for performance-related columns and identify the minimum value."
    
    if not response["blob_name"] and not response["prefix"]:
        if "file" in user_input_lower or "document" in user_input_lower:
            file_match = re.search(r'([a-zA-Z0-9_/-]+\.(csv|json|txt|pdf))', user_input)
            if file_match:
                response["blob_name"] = file_match.group(1)
                response["confidence"] += 0.3
        else:
            response["action"] = "list_and_analyze_files"
            response["prefix"] = "analytics_data/"
            response["confidence"] += 0.2
    
    # Determine action based on findings
    if response["blob_name"]:
        response["action"] = "analyze_specific_file"
        response["confidence"] += 0.2
    elif response["prefix"]:
        response["action"] = "list_and_analyze_files"
        response["confidence"] += 0.1
    
    return response


def find_latest_metrics_file() -> str:
    """Find the most recent daily metrics file"""
    try:
        blob_list = AZURE_BLOB_CONNECTOR.get_file_list(
            "nova-knows",
            prefix="analytics_data/daily_metrics_",
            file_extension=".json"
        )
        if blob_list:
            blob_list.sort(reverse=True)
            return blob_list[0]
        return f"{blob_list[0]}"
    except:
        return f"{blob_list[0]}"


def extract_specific_value_from_csv(content: str, ticker: str, indicator: str) -> str:
    """Extract specific value from CSV data for a given ticker and indicator"""
    try:
        if isinstance(content, str):
            df = pd.read_csv(pd.compat.StringIO(content))
        else:
            df = content
            
        print(f"DataFrame columns: {df.columns.tolist()}")
        print(f"Looking for ticker: {ticker}, indicator: {indicator}")
        
        # case-insensitive matching
        df.columns = df.columns.str.upper()
        ticker = ticker.upper()
        
        ticker_columns = ['TICKER', 'SYMBOL', 'CODE', 'STOCK', 'STOCK_CODE', 'STOCK_TICKER']
        ticker_col = None
        for col in ticker_columns:
            if col in df.columns:
                ticker_col = col
                break
        
        if not ticker_col:
            return f"Could not find ticker column in data. Available columns: {', '.join(df.columns)}"
        
        # Look for the specific ticker
        ticker_data = df[df[ticker_col] == ticker]
        if ticker_data.empty:
            ticker_data = df[df[ticker_col].astype(str).str.contains(ticker, na=False)]
            if ticker_data.empty:
                return f"Ticker {ticker} not found in the data. Available tickers: {df[ticker_col].unique()}"
        
        # MA columns for testing purpose
        ma_columns = [col for col in df.columns if 'MA' in col or 'MOVING' in col.upper()]
        print(f"Found MA columns: {ma_columns}")
        
        if indicator and 'MA' in indicator:
            ma_period = re.search(r'(\d+)', indicator)
            if ma_period:
                target_ma = f"{ma_period.group(1)}MA"
                # Look for exact match first
                for col in ma_columns:
                    if target_ma in col.upper():
                        value = ticker_data[col].iloc[0]
                        return f"{ticker} {target_ma}: {value}"
        
        result_lines = [f"Data for {ticker}:"]
        for _, row in ticker_data.iterrows():
            for col in df.columns:
                if col != ticker_col:
                    result_lines.append(f"  {col}: {row[col]}")
        
        return "\n".join(result_lines)
        
    except Exception as e:
        return f"Error extracting data: {str(e)}"


@mcp.tool()
def analyze_specific_file(container_name: str, blob_name: str, analysis_type: str = "summary", specific_instruction: str = "") -> str:
    """Analyze a specific file in Azure Blob Storage
    
    Args:
        container_name: Name of the Azure Blob container
        blob_name: Path to the specific blob/file
        analysis_type: Type of analysis to perform
        specific_instruction: Specific question or instruction for the analysis
    """
    try:
        file_info = AZURE_BLOB_CONNECTOR.get_file(container_name, blob_name)
        content = AZURE_BLOB_CONNECTOR.read_file_content(file_info)
        
        if "raw_data/daily_price" in blob_name and specific_instruction:
       
            ticker_match = re.search(r'(\d{4}\.(HK|SS|SZ|T|AX))', specific_instruction, re.IGNORECASE)
            ma_match = re.search(r'(\d+)\s*MA', specific_instruction, re.IGNORECASE)
            
            if ticker_match and ma_match:
                ticker = ticker_match.group(1).upper()
                ma_indicator = f"{ma_match.group(1)}MA"
                
                csv_result = extract_specific_value_from_csv(content, ticker, ma_indicator)
                if "not found" not in csv_result.lower() and "error" not in csv_result.lower():
                    return f"Analysis of {blob_name}:\n\n{csv_result}"
        
        if isinstance(content, (pd.DataFrame, dict, list)):
            content_str = str(content)
        elif not isinstance(content, str):
            content_str = content.decode('utf-8') if isinstance(content, bytes) else str(content)
        else:
            content_str = content
        
        analysis = analyze_content(content_str, analysis_type, specific_instruction)
        return f"Analysis of {blob_name}:\n\n{analysis}"
        
    except Exception as e:
        return f"Error analyzing {blob_name}: {str(e)}"


@mcp.tool()
def list_and_analyze_files(container_name: str, prefix: str = None, file_extension: str = None, analysis_type: str = "bullet_points", specific_instruction: str = "") -> str:
    """List files in a container and analyze them
    
    Args:
        container_name: Name of the Azure Blob container
        prefix: Folder prefix to filter files
        file_extension: File extension to filter by (e.g., '.csv', '.txt')
        analysis_type: Type of analysis to perform
        specific_instruction: Specific question or instruction for the analysis
    """
    try:
        blob_list = AZURE_BLOB_CONNECTOR.get_file_list(
            container_name, 
            prefix=prefix, 
            file_extension=file_extension
        )
        
        # remove 'foreign_exchange' in blob_list, remove it for testing purpose
        blob_list = [blob for blob in blob_list if 'foreign_exchange' not in blob]

        if not blob_list:
            return f"No files found in container '{container_name}' with prefix '{prefix}' and extension '{file_extension}'"
        
        results = []
        results.append(f"Found {len(blob_list)} files:")
        
        for blob_name in blob_list:
            try:
                file_info = AZURE_BLOB_CONNECTOR.get_file(container_name, blob_name)
                content = AZURE_BLOB_CONNECTOR.read_file_content(file_info)
                
                if isinstance(content, (pd.DataFrame, dict, list)):
                    content_str = str(content)
                elif not isinstance(content, str):
                    content_str = content.decode('utf-8') if isinstance(content, bytes) else str(content)
                else:
                    content_str = content
                
                analysis = analyze_content(content_str, analysis_type, specific_instruction)
                results.append(f"\n{'='*50}")
                results.append(f"File: {blob_name}")
                results.append(f"{'='*50}")
                results.append(analysis)
                
            except Exception as e:
                results.append(f"\nError analyzing {blob_name}: {str(e)}")
        
        return "\n".join(results)
        
    except Exception as e:
        return f"Error processing container: {str(e)}"


@mcp.tool()
def natural_language_query(user_input: str) -> str:
    """Process natural language queries about Azure Blob Storage files
    
    Args:
        user_input: Natural language query about what to analyze
    """
    try:
        parsed_query = parse_natural_language_query(user_input)
        
        print(f"Parsed query: {parsed_query}")
        
        if parsed_query["action"] == "analyze_specific_file" and parsed_query["blob_name"]:
            return analyze_specific_file(
                container_name=parsed_query["container_name"],
                blob_name=parsed_query["blob_name"],
                analysis_type=parsed_query["analysis_type"],
                specific_instruction=parsed_query["specific_instruction"]
            )
        
        elif parsed_query["action"] == "list_and_analyze_files":
            return list_and_analyze_files(
                container_name=parsed_query["container_name"],
                prefix=parsed_query["prefix"],
                file_extension=parsed_query["file_extension"],
                analysis_type=parsed_query["analysis_type"],
                specific_instruction=parsed_query["specific_instruction"]
            )
        
        else:
            return list_and_analyze_files(
                container_name="nova-knows",
                prefix="analytics_data/",
                analysis_type="specific_query",
                specific_instruction=user_input
            )
            
    except Exception as e:
        return f"Error processing your query: {str(e)}"


if __name__ == "__main__":
    mcp.run(transport="stdio")


