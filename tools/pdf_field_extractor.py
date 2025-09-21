import os
import json
import logging
from typing import Dict, List, Optional
from openai import AzureOpenAI
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class OpenAIDataExtractor:
    """
    Extracts structured resume data from OCRed text (PDF/JPG)
    using Azure OpenAI with specialized prompts.
    """
    
    def __init__(self):
        """Initialize the Resume Data Extractor with Azure OpenAI client."""
        self.azure_endpoint = os.getenv("OPENAI_ENDPOINT") or ""
        self.api_key = os.getenv("OPENAI_KEY") or ""
        self.api_version = "2024-02-01"
        self.model_name = "gpt-4.1-mini"  # Adjust based on your deployment
        
        if not self.azure_endpoint or not self.api_key:
            raise ValueError("Azure OpenAI configuration missing. Please set OPENAI_ENDPOINT and OPENAI_KEY in your .env file.")
        
        try:
            self.client = AzureOpenAI(
                azure_endpoint=self.azure_endpoint,
                api_key=self.api_key,
                api_version=self.api_version
            )
            logger.info("Successfully initialized Azure OpenAI client")
        except Exception as e:
            logger.error(f"Failed to initialize Azure OpenAI client: {e}")
            raise
    
    def get_extraction_prompt(self, document_text: str) -> str:
        """
        Generate the specialized prompt for resume data extraction.
        """
        prompt = f"""You are an AI agent specialized in extracting structured data from OCRed documents containing resume/CV information. Your task is to carefully analyze the provided document text and extract the following specific fields.
 
            ## Required Fields to Extract:
 
            Extract the following information and return it in JSON format. If any field cannot be found or determined from the document, return "NA" for that field:
 
            - **FULL_NAME**: Complete name of the person (e.g., "John Smith", "Sarah Johnson")
            - **PHONE**: Phone number (e.g., "+1-555-123-4567", "(555) 123-4567")
            - **ADDRESS**: Full address including city, state/province, country (e.g., "123 Main St, New York, NY 10001, USA")
            - **LINKEDIN_URL**: LinkedIn profile URL (e.g., "linkedin.com/in/johnsmith")
            - **CURRENT_POSITION**: Current job title or most recent position (e.g., "Senior Software Engineer", "Marketing Manager")
            - **CURRENT_COMPANY**: Current employer or most recent company (e.g., "Google Inc.", "Microsoft Corporation")
            - **YEARS_OF_EXPERIENCE**: Total years of professional experience (e.g., "5 years", "10+ years")
            - **EDUCATION_DEGREE**: Highest degree obtained (e.g., "Bachelor of Science", "Master of Business Administration")
            - **EDUCATION_FIELD**: Field of study (e.g., "Computer Science", "Business Administration")
            - **EDUCATION_INSTITUTION**: University or college name (e.g., "Stanford University", "MIT")
            - **EDUCATION_YEAR**: Year of graduation (e.g., "2020", "2018-2020")
            - **TOP_SKILLS**: Key skills mentioned (comma-separated, e.g., "Python, JavaScript, Project Management")
            - **CERTIFICATIONS**: Professional certifications (comma-separated, e.g., "PMP, AWS Certified, Google Analytics")
            - **LANGUAGES**: Languages spoken (comma-separated with proficiency if mentioned, e.g., "English (Native), Spanish (Fluent)")
            - **WORK_AUTHORIZATION**: Work authorization status if mentioned (e.g., "US Citizen", "Authorized to work in EU")
            - **SUMMARY**: Brief professional summary or objective (first 2-3 sentences if available)
 
            ## Field Recognition Guide:
            Common ways these fields might appear in resumes:
 
            **FULL_NAME**: Usually appears at the top of resume, may be in header, footer, or prominent text
            **PHONE**: Various formats like (xxx) xxx-xxxx, xxx-xxx-xxxx, +1-xxx-xxx-xxxx, international formats
            **ADDRESS**: Street address, city, state/province, zip/postal code, country
            **LINKEDIN_URL**: linkedin.com/in/username, may appear as LinkedIn profile, LinkedIn URL
            **CURRENT_POSITION**: Job titles like Manager, Engineer, Analyst, Director, etc.
            **CURRENT_COMPANY**: Company names, may include Inc., Corp., LLC, Ltd.
            **YEARS_OF_EXPERIENCE**: "X years", "X+ years", "Over X years", may be calculated from work history
            **EDUCATION_DEGREE**: Bachelor's, Master's, PhD, Associate, Diploma, Certificate
            **EDUCATION_FIELD**: Computer Science, Business, Engineering, Marketing, etc.
            **EDUCATION_INSTITUTION**: University names, College names, School names
            **EDUCATION_YEAR**: Graduation year, year range (e.g., 2018-2022)
            **TOP_SKILLS**: Technical skills, soft skills, programming languages, tools
            **CERTIFICATIONS**: Professional certifications, licenses, credentials
            **LANGUAGES**: English, Spanish, French, etc. with proficiency levels
            **WORK_AUTHORIZATION**: Citizenship status, visa status, work permit information
            **SUMMARY**: Professional summary, career objective, personal statement
 
            ## OCR Error Awareness:
            Common OCR mistakes: O→0, I→1, S→5, G→6, B→8, Z→2, rn→m, cl→d, vv→w
            Watch for corrupted phone numbers and addresses
 
            ## Extraction Guidelines:
            - Names may appear in various cases (UPPER, lower, Title Case)
            - Phone numbers may have various formatting - extract digits and common separators
            - Company names may include legal suffixes (Inc., Corp., LLC, etc.)
            - Skills may be listed in bullets, comma-separated, or in sections
            - Education information often appears in dedicated sections
            - Preserve original formats - let post-processing handle standardization
            - When in doubt, extract the data rather than rejecting it
 
            ## Instructions:
            1. Carefully read through the entire OCRed document text
            2. Look for variations in terminology (e.g., "vessel name" vs "ship name", "mt" vs "metric tons")
            3. Pay attention to tables, headers, and structured sections
            4. Cross-reference information if the same data appears in multiple locations
            5. For dates and times, preserve the original format found in the document
            6. Return "NA" for any field that cannot be definitively determined
            7. Format your response as clean, valid JSON      
 
            ## Output Format:
            Return your findings in the following JSON structure:
 
            ```json
            {{
            "FULL_NAME": "",
            "PHONE": "",
            "ADDRESS": "",
            "LINKEDIN_URL": "",
            "CURRENT_POSITION": "",
            "CURRENT_COMPANY": "",
            "YEARS_OF_EXPERIENCE": "",
            "EDUCATION_DEGREE": "",
            "EDUCATION_FIELD": "",
            "EDUCATION_INSTITUTION": "",
            "EDUCATION_YEAR": "",
            "TOP_SKILLS": "",
            "CERTIFICATIONS": "",
            "LANGUAGES": "",
            "WORK_AUTHORIZATION": "",
            "SUMMARY": ""
            }}
            ```
 
            ## Document Text to Analyze:
 
            {document_text}
 
            Now please analyze the provided OCRed resume/CV text and extract the requested information."""
       
        return prompt
    
    def extract_resume_data(self, document_text: str) -> Dict:
        """
        Extract resume data from document text using Azure OpenAI.
        
        Args:
            document_text (str): The OCRed text from the resume document
            
        Returns:
            Dict: Extracted resume data
        """
        try:
            prompt = self.get_extraction_prompt(document_text)
            
            # Truncate text if too long (Azure OpenAI has token limits)
            max_chars = 12000  # Conservative limit to avoid token issues
            if len(document_text) > max_chars:
                document_text = document_text[:max_chars] + "\n[...TRUNCATED...]"
                logger.warning(f"Document text truncated to {max_chars} characters due to length")
            
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {
                        "role": "system", 
                        "content": "You are an expert at extracting structured resume/CV data from documents. Always return valid JSON with the exact field names specified."
                    },
                    {
                        "role": "user", 
                        "content": prompt
                    }
                ],
                temperature=0.0,  # Low temperature for consistent results
                max_tokens=1000,   # Enough for the JSON response
                response_format={"type": "json_object"}
            )
            
            result_text = response.choices[0].message.content or "{}"
            
            # Try to parse the JSON response
            try:
                # Extract JSON from the response (in case there's extra text)
                extracted_data = json.loads(result_text)
                
                logger.info("Successfully extracted resume data using Azure OpenAI")
                return extracted_data
                
            except json.JSONDecodeError as e:
                logger.error(f"Failed to parse JSON response: {e}")
                logger.error(f"Raw response: {result_text}")
                return {
                    "error": "JSON parsing failed",
                    "raw_response": result_text
                }
                
        except Exception as e:
            logger.error(f"Failed to extract resume data: {e}")
            return {
                "error": str(e)
            }
    
    def process_parsed_text_file(self, text_file_path: str, output_dir: str = "test-extract") -> Dict:
        """
        Process a single parsed text file and extract resume data.
        Includes comprehensive metadata in the extracted data.
        
        Args:
            text_file_path (str): Path to the text file containing parsed resume content
            output_dir (str): Directory to save the extraction results
            
        Returns:
            Dict: Processing results including extracted data with metadata
        """
        if not os.path.exists(text_file_path):
            logger.error(f"Text file not found: {text_file_path}")
            return {"error": "Text file not found"}
        
        try:
            # Create output directory if it doesn't exist
            os.makedirs(output_dir, exist_ok=True)
            
            # Read the parsed text
            with open(text_file_path, 'r', encoding='utf-8') as f:
                full_content = f.read()
            
            logger.info(f"Processing text file: {text_file_path}")
            
            # Extract metadata from the text file if it exists
            metadata = {}
            document_text = full_content
            
            # Check if the file contains metadata header
            if "=== DOCUMENT METADATA ===" in full_content:
                try:
                    # Split content to extract metadata and document text
                    parts = full_content.split("=== EXTRACTED TEXT CONTENT ===")
                    if len(parts) >= 2:
                        metadata_section = parts[0]
                        document_text = parts[1].replace("=== END DOCUMENT ===", "").strip()
                        
                        # Parse metadata from the header
                        metadata_lines = metadata_section.split('\n')
                        for line in metadata_lines:
                            if ':' in line and not line.startswith('==='):
                                key, value = line.split(':', 1)
                                metadata[key.strip()] = value.strip()
                                
                        logger.info(f"Extracted metadata from text file: {len(metadata)} fields")
                    else:
                        document_text = full_content
                except Exception as e:
                    logger.warning(f"Failed to parse metadata from text file: {e}")
                    document_text = full_content
            
            logger.info(f"Document length: {len(document_text)} characters")
            
            # Extract resume data
            extracted_data = self.extract_resume_data(document_text)
            
            # Add metadata to the extracted data
            import datetime
            processing_timestamp = datetime.datetime.now().isoformat()
            
            # Create comprehensive result with metadata
            filename_base = os.path.splitext(os.path.basename(text_file_path))[0]
            
            # Enhanced extracted data structure with metadata
            enhanced_extracted_data = {
                "document_metadata": {
                    "original_filename": metadata.get("Original Filename", ""),
                    "original_file_path": metadata.get("Original File Path", ""),
                    "file_size": metadata.get("File Size", ""),
                    "file_modified": metadata.get("File Modified", ""),
                    "extraction_timestamp": metadata.get("Processing Timestamp", ""),
                    "extraction_method": metadata.get("Extraction Method", "OCR"),
                    "parser_version": metadata.get("Parser Version", ""),
                    "text_length": metadata.get("Text Length", ""),
                    "processed_by": "OpenAIDataExtractor",
                    "extraction_processing_timestamp": processing_timestamp,
                    "source_text_file": text_file_path,
                    "filename_base": filename_base
                },
                "extracted_fields": extracted_data
            }
            
            # Prepare result
            result = {
                "text_file": text_file_path,
                "filename_base": filename_base,
                "document_length": len(document_text),
                "extracted_data": enhanced_extracted_data,
                "success": "error" not in extracted_data
            }
            
            # Save enhanced extracted data as JSON
            output_file = os.path.join(output_dir, f"{filename_base}_resume_data.json")
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(enhanced_extracted_data, f, indent=2, ensure_ascii=False)
            
            result["output_file"] = output_file
            
            logger.info(f"Enhanced data with metadata saved to: {output_file}")
            logger.info(f"Original filename preserved: {metadata.get('Original Filename', 'N/A')}")
            return result
            
        except Exception as e:
            logger.error(f"Failed to process text file {text_file_path}: {e}")
            return {
                "text_file": text_file_path,
                "error": str(e),
                "success": False
            }
    
    def process_all_parsed_texts(self, parsed_dir: str = "test-parsed", output_dir: str = "test-extract") -> List[Dict]:
        """
        Process all parsed text files in the directory and extract resume data.
        
        Args:
            parsed_dir (str): Directory containing parsed text files
            output_dir (str): Directory to save the extracted JSON files
            
        Returns:
            List[Dict]: Results for each processed file
        """
        if not os.path.exists(parsed_dir):
            logger.error(f"Parsed directory not found: {parsed_dir}")
            return []
        
        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)
        
        # Find all text files (excluding info files)
        text_files = [
            f for f in os.listdir(parsed_dir) 
            if f.endswith('.txt') and not f.endswith('_info.txt')
        ]
        
        if not text_files:
            logger.warning(f"No text files found in {parsed_dir}")
            return []
        
        logger.info(f"Found {len(text_files)} text files to process")
        
        results = []
        for text_file in text_files:
            text_file_path = os.path.join(parsed_dir, text_file)
            try:
                result = self.process_parsed_text_file(text_file_path, output_dir)
                results.append(result)
            except Exception as e:
                logger.error(f"Failed to process {text_file}: {e}")
                results.append({
                    "text_file": text_file_path,
                    "error": str(e),
                    "success": False
                })
        
        return results


def test_azure_openai_connection():
    """Test the Azure OpenAI connection."""
    try:
        extractor = OpenAIDataExtractor()
        logger.info("✓ Azure OpenAI connection test successful")
        return True
    except Exception as e:
        logger.error(f"✗ Azure OpenAI connection test failed: {e}")
        return False
