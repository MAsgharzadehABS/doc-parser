# Document Processing System with Enhanced Metadata

A comprehensive system for processing JPG images using OCR and Azure OpenAI for structured resume data extraction. **Features enhanced metadata preservation throughout the entire processing pipeline.**

## 🚀 Features

- **📄 OCR Text Extraction**: Uses Tesseract OCR optimized for poor quality scanned images
- **🤖 Azure OpenAI Integration**: Leverages Azure OpenAI for intelligent resume data extraction
- **📋 Resume Data Specialization**: Specifically designed to extract resume/CV information and professional data fields
- **📦 Batch Processing**: Process multiple JPG images at once with progress tracking
- **📊 Structured Output**: Generates clean JSON output with standardized fields and comprehensive metadata
- **🏷️ Enhanced Metadata Preservation**: **NEW!** Complete metadata tracking including original filenames, processing timestamps, file sizes, and extraction methods
- **🔍 Full Traceability**: Every output file can be traced back to its original source with complete audit trail
- **📝 Filename Preservation**: Maintains original JPG filenames throughout all processing stages

## 🏗️ System Architecture

The system works in two main steps with **enhanced metadata tracking**:

1. **📄 JPG OCR Extraction**: Extract text from scanned JPG images using Tesseract OCR and save to `files/parsed/` folder **with comprehensive metadata headers**
2. **🤖 Data Extraction**: Use Azure OpenAI to extract structured resume data **with preserved source metadata** and save to `files/extracted/` folder

## 🛠️ Installation

### Prerequisites

#### 1. **Tesseract OCR** (Required for scanned image processing)

**Installing Tesseract OCR on Windows:**

1. **Download Tesseract installer:**
   - Go to: https://github.com/UB-Mannheim/tesseract/wiki
   - Download the latest Windows installer (e.g., `tesseract-ocr-w64-setup-v5.3.3.20231005.exe`)

2. **Install Tesseract:**
   - Run the installer as Administrator
   - During installation, note the installation path (usually `C:\Program Files\Tesseract-OCR\`)
   - Make sure to check "Add to PATH" during installation

3. **Verify installation:**
   ```bash
   tesseract --version
   ```

### Python Environment Setup

1. Clone the repository and navigate to the project directory
2. Create a virtual environment:
   ```bash
   python -m venv venv
   venv\Scripts\activate  # On Windows
   # or
   source venv/bin/activate  # On macOS/Linux
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## ⚙️ Configuration

Create a `.env` file in the project root with your Azure configuration:

```env
# Azure Blob Storage Configuration (optional)
SAS_TOKEN=your_sas_token_here
CONTAINER_NAME=your_container_name_here

# Azure OpenAI Configuration (required)
OPENAI_ENDPOINT=https://your-openai-resource.openai.azure.com/
OPENAI_KEY=your_azure_openai_api_key_here
```

## 🚀 Usage

### Process Multiple JPG Images

Place your JPG files in the `files/raw_inputs/` directory and run:

```bash
python main.py
```

This will:
1. ✅ Extract text from all JPG images in the `files/raw_inputs/` directory using OCR **with metadata headers**
2. 📁 Save extracted text to `files/parsed/` folder (preserving original filenames)
3. 🤖 Extract resume data using Azure OpenAI **with preserved metadata** to `files/extracted/` folder
4. 💾 Save results as enhanced JSON files with comprehensive metadata


## 📋 Extracted Data Fields

The system extracts the following resume/CV information fields:

- **FULL_NAME**: Complete name of the person
- **PHONE**: Phone number
- **ADDRESS**: Full address including city, state/province, country
- **LINKEDIN_URL**: LinkedIn profile URL
- **CURRENT_POSITION**: Current job title or most recent position
- **CURRENT_COMPANY**: Current employer or most recent company
- **YEARS_OF_EXPERIENCE**: Total years of professional experience
- **EDUCATION_DEGREE**: Highest degree obtained
- **EDUCATION_FIELD**: Field of study
- **EDUCATION_INSTITUTION**: University or college name
- **EDUCATION_YEAR**: Year of graduation
- **TOP_SKILLS**: Key skills mentioned (comma-separated)
- **CERTIFICATIONS**: Professional certifications (comma-separated)
- **LANGUAGES**: Languages spoken (comma-separated with proficiency)
- **WORK_AUTHORIZATION**: Work authorization status if mentioned
- **SUMMARY**: Brief professional summary or objective

## 📁 Output Files with Enhanced Metadata

The system generates several types of output files, **all with comprehensive metadata preservation**:

### Text Extraction Output (`files/parsed/`)
- `{original_jpg_name}.txt`: **Enhanced format** with metadata header + extracted text
- `{original_jpg_name}_info.txt`: Detailed metadata about extraction process

### Resume Data Output (`files/extracted/`)
- `{original_jpg_name}_resume_data.json`: **Enhanced JSON** with metadata + structured data
- `resume_extraction_results.json`: **Enhanced consolidated results** with processing summary

### 🆕 Enhanced File Format Examples:

#### Enhanced Text File Format (`files/parsed/document.txt`):
```
=== DOCUMENT METADATA ===
Original Filename: important_document.jpg
Original File Path: /path/to/important_document.jpg
File Size: 123456 bytes
File Modified: 2024-01-15T10:30:00.123456
Processing Timestamp: 2024-01-15T11:00:00.123456
Extraction Method: OCR (Tesseract)
OCR Configuration: Enhanced for poor quality scanned images
Text Length: 2500 characters
Parser Version: JPGTextParser v1.0
=== END METADATA ===

=== EXTRACTED TEXT CONTENT ===
[actual OCR extracted text content...]
=== END DOCUMENT ===
```

#### Enhanced JSON File Format (`files/extracted/document_resume_data.json`):
```json
{
  "document_metadata": {
    "original_filename": "important_document.jpg",
    "original_file_path": "/path/to/important_document.jpg",
    "file_size": "123456 bytes",
    "file_modified": "2024-01-15T10:30:00.123456",
    "extraction_timestamp": "2024-01-15T11:00:00.123456",
    "extraction_method": "OCR",
    "parser_version": "JPGTextParser v1.0",
    "text_length": "2500 characters",
    "processed_by": "OpenAIDataExtractor",
    "extraction_processing_timestamp": "2024-01-15T11:05:00.123456",
    "source_text_file": "/path/to/files/parsed/document.txt",
    "filename_base": "document"
  },
  "extracted_fields": {
    "FULL_NAME": "John Smith",
    "CURRENT_POSITION": "Senior Software Engineer",
    // ... other extracted fields
  }
}
```

## 📦 Dependencies

- **📄 OCR Processing**: pytesseract, Pillow, Tesseract OCR
- **🤖 Azure Integration**: openai (Azure OpenAI client)
- **🛠️ Utilities**: python-dotenv
- **☁️ Azure Storage** (optional): azure-storage-blob, azure-core

## 🐛 Troubleshooting

### Common Issues

1. **Tesseract OCR not found**: 
   - Install Tesseract OCR following the instructions above
   - Ensure it's added to your system PATH
   - Restart your terminal after installation

2. **Azure OpenAI connection failed**: 
   - Check your `OPENAI_ENDPOINT` and `OPENAI_KEY` in `.env`
   - Verify your Azure OpenAI deployment name

3. **No text extracted**: 
   - Ensure JPG images contain readable text
   - Check if Tesseract is properly installed
   - Try adjusting OCR settings for very poor quality images

4. **Metadata not showing**: 
   - Ensure you're using the updated version of the code
   - Check that text files in `files/parsed/` contain metadata headers
   - Verify JSON files in `files/extracted/` have `document_metadata` section

### Test Components

#### Test Tesseract OCR Installation:
```bash
tesseract --version
```

## 🔧 OCR Optimization for Poor Quality Images

The system includes several optimizations for poor quality scanned images:

- **📈 Advanced image preprocessing** with contrast and brightness enhancement
- **⚙️ Enhanced OCR configuration** with character whitelisting
- **🛡️ Error handling** for corrupted or unreadable images
- **🎯 Custom Tesseract settings** optimized for image formats
- **📊 Comprehensive metadata tracking** for quality assessment

## 🆕 Enhanced Metadata Features

### What's New:
- **📄 Source File Tracking**: Every output file knows its original JPG source
- **⏰ Timestamp Tracking**: Complete processing timeline from start to finish
- **📏 Size and Length Tracking**: File sizes and text lengths for quality assessment
- **🔧 Method Tracking**: Which extraction methods were used
- **📝 Version Tracking**: Parser and extractor version information
- **🔗 File Linking**: Clear links between original JPG images, parsed text, and extracted data

### Benefits:
- **🔍 Full Traceability**: Know exactly where any piece of data came from
- **📊 Quality Assessment**: Evaluate extraction quality with size and length metrics
- **🕒 Audit Trail**: Complete processing history for compliance
- **🔄 Reproducibility**: Recreate processing with version and method information
- **🗂️ Data Management**: Easy organization and reference of processed documents

## 📂 File Structure

```
ws-doc-processing/
├── main.py                              # Main processing pipeline with metadata
├── requirements.txt                     # Python dependencies
├── .env                                 # Configuration (create this)
├── files/                              # Document processing directories
│   ├── raw_inputs/                     # Original JPG files for processing
│   ├── parsed/                         # Parsed text files with OCR results
│   └── extracted/                      # Extracted JSON data with metadata
├── tools/
│   ├── jpg_text_parser.py             # Enhanced OCR text extraction with metadata
│   ├── pdf_field_extractor.py         # Enhanced Azure OpenAI extraction with metadata
│   └── blob_handler.py                # Azure Blob Storage (optional)
└── README.md                          # This file
```

## 📄 License

This project is for document processing applications with enhanced metadata tracking and traceability features. 