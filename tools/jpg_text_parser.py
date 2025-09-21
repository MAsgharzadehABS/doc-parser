import os
import logging
from typing import Dict, List, Optional
import pytesseract
from PIL import Image, ImageEnhance, ImageFilter
from pathlib import Path
import datetime
import cv2
import random
import numpy as np

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class JPGTextParser:
    """
    A focused JPG text parser that extracts text using OCR for scanned images
    and saves results to the test-parsed/ directory with original filenames.
    Enhanced with advanced image preprocessing for poor quality handwritten documents.
    """
    
    def __init__(self):
        """Initialize the JPG Text Parser."""
        # Ensure tesseract is available
        try:
            pytesseract.get_tesseract_version()
            logger.info("Tesseract OCR is available")
        except Exception as e:
            logger.error(f"Tesseract OCR not available: {e}")
            logger.error("Please install Tesseract OCR to process scanned JPG images")
            raise RuntimeError("Tesseract OCR is required for processing scanned images")
    
    def preprocess_image_for_ocr(self, image):
        """
        Apply advanced image preprocessing to improve OCR accuracy on poor quality handwritten documents.
        
        Args:
            image: PIL Image object
            
        Returns:
            PIL Image: Preprocessed image optimized for OCR
        """
        try:
            # Convert PIL Image to OpenCV format
            image_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            
            # Convert to grayscale
            gray = cv2.cvtColor(image_cv, cv2.COLOR_BGR2GRAY)
            
            # Apply Gaussian blur to reduce noise
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            
            # Apply adaptive thresholding for better binarization
            # This works better than simple thresholding for uneven lighting
            thresh = cv2.adaptiveThreshold(
                blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
            )
            
            # Morphological operations to clean up the image
            # Remove small noise
            kernel = np.ones((1, 1), np.uint8)
            opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
            
            # Close small gaps in characters
            kernel = np.ones((2, 2), np.uint8)
            closing = cv2.morphologyEx(opening, cv2.MORPH_CLOSE, kernel, iterations=1)
            
            # Dilation to make text slightly thicker (helpful for thin handwriting)
            kernel = np.ones((1, 1), np.uint8)
            dilated = cv2.dilate(closing, kernel, iterations=1)
            
            # Apply median filter to reduce remaining noise
            filtered = cv2.medianBlur(dilated, 3)
            
            # Optional: Sharpen the image
            kernel_sharpen = np.array([[-1,-1,-1],
                                      [-1, 9,-1],
                                      [-1,-1,-1]])
            sharpened = cv2.filter2D(filtered, -1, kernel_sharpen)
            
            # Convert back to PIL Image
            processed_image = Image.fromarray(sharpened)
            
            # Enhance contrast and brightness using PIL
            enhancer = ImageEnhance.Contrast(processed_image)
            processed_image = enhancer.enhance(1.5)  # Increase contrast
            
            enhancer = ImageEnhance.Brightness(processed_image)
            processed_image = enhancer.enhance(1.1)  # Slightly increase brightness
            
            # Resize image for better OCR (tesseract works better on larger images)
            width, height = processed_image.size
            if width < 300 or height < 300:
                scale_factor = max(300/width, 300/height)
                new_width = int(width * scale_factor)
                new_height = int(height * scale_factor)
                processed_image = processed_image.resize((new_width, new_height), Image.Resampling.LANCZOS)
            
            return processed_image
            
        except Exception as e:
            logger.warning(f"Image preprocessing failed, using original image: {e}")
            return image
    
    def extract_text_with_ocr_config(self, processed_image):
        """
        Extract text using a single OCR configuration.
        
        Args:
            processed_image: PIL Image object (preprocessed)
            
        Returns:
            str: OCR result
        """
        # Use single OCR configuration
        custom_config = r'--oem 3 --psm 6 -c tessedit_char_whitelist=0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz.,:-_/()[]@%+&'
        
        try:
            text = pytesseract.image_to_string(
                processed_image, 
                config=custom_config,
                lang='eng'
            )
            return text
        except Exception as e:
            logger.error(f"OCR extraction failed: {e}")
            return ""
    
    def extract_text_ocr(self, jpg_path: str, output_dir: Optional[str] = None, filename_base: Optional[str] = None) -> str:
        """
        Extract text using OCR with advanced preprocessing (optimized for scanned JPG images with poor quality).
        
        Args:
            jpg_path (str): Path to the JPG file
            output_dir (str): Directory to save processed images (optional)
            filename_base (str): Base filename for saving processed images (optional)
            
        Returns:
            str: Extracted text from OCR
        """
        try:
            logger.info(f"Loading JPG image for OCR: {jpg_path}")
            
            # Load the JPG image directly
            image = Image.open(jpg_path)
            
            # Convert to RGB if necessary (in case of RGBA or other formats)
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            logger.info(f"Processing image with enhanced OCR preprocessing...")
            
            # Apply advanced image preprocessing
            processed_image = self.preprocess_image_for_ocr(image)

            # Save the processed image if output directory and filename are provided
            if output_dir and filename_base:
                try:
                    os.makedirs(output_dir, exist_ok=True)
                    processed_image_path = os.path.join(output_dir, f"{filename_base}_processed.png")
                    original_image_path = os.path.join(output_dir, f"{filename_base}_original.png")
                    
                    # Save both original and processed images for comparison
                    image.save(original_image_path, "PNG")
                    processed_image.save(processed_image_path, "PNG")
                    logger.info(f"Saved original image to: {original_image_path}")
                    logger.info(f"Saved processed image to: {processed_image_path}")
                except Exception as e:
                    logger.warning(f"Failed to save processed images: {e}")

            # Extract text using OCR configuration
            text = self.extract_text_with_ocr_config(processed_image)
            
            # Post-processing to clean up common OCR errors
            if text.strip():
                # Remove excessive whitespace
                text = ' '.join(text.split())
                
                # Optional: Apply common OCR error corrections here if needed
                # text = self.apply_ocr_corrections(text)
                
                text = f"--- JPG Image ---\n{text.strip()}\n\n"
            
            logger.info(f"Enhanced OCR extraction completed. Extracted {len(text)} characters")
            return text.strip()
            
        except Exception as e:
            logger.error(f"Failed to extract text with enhanced OCR from {jpg_path}: {e}")
            return ""
    
    def parse_and_save(self, jpg_path: str, output_dir: str = "test-parsed") -> Dict:
        """
        Parse JPG using enhanced OCR and save extracted text to the specified directory.
        Preserves the original JPG filename and includes comprehensive metadata.
        
        Args:
            jpg_path (str): Path to the JPG file
            output_dir (str): Directory to save parsed text files
            
        Returns:
            Dict: Parsing results with metadata
        """
        logger.info(f"Starting enhanced OCR text extraction for: {jpg_path}")
        
        if not os.path.exists(jpg_path):
            logger.error(f"JPG file not found: {jpg_path}")
            return {"error": "File not found", "success": False}
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Get original filename without extension (preserving special characters)
        original_filename = os.path.basename(jpg_path)
        filename_base = os.path.splitext(original_filename)[0]
        
        logger.info(f"Processing file: {original_filename}")
        logger.info(f"Base name for output: {filename_base}")
        
        # Extract text using enhanced OCR and save processed images
        extracted_text = self.extract_text_ocr(jpg_path, output_dir, filename_base)
        
        if not extracted_text or len(extracted_text.strip()) < 10:
            logger.warning(f"No meaningful text could be extracted from {jpg_path}")
            return {
                "jpg_path": jpg_path,
                "filename": original_filename,
                "filename_base": filename_base,
                "error": "No meaningful text extracted via enhanced OCR",
                "success": False
            }
        
        # Get file metadata
        file_stats = os.stat(jpg_path)
        processing_timestamp = datetime.datetime.now().isoformat()
        
        # Generate image file paths for documentation
        image_files = [
            f"{filename_base}_original.png",
            f"{filename_base}_processed.png"
        ]
        
        # Create comprehensive metadata header
        metadata_header = f"""=== DOCUMENT METADATA ===

        Original Filename: {original_filename}
        Original File Path: {jpg_path}
        File Size: {file_stats.st_size} bytes
        File Modified: {datetime.datetime.fromtimestamp(file_stats.st_mtime).isoformat()}
        Processing Timestamp: {processing_timestamp}
        Extraction Method: Enhanced OCR (Tesseract with Advanced Preprocessing)
        OCR Configuration: PSM 6 with custom character whitelist
        Image Preprocessing: Gaussian blur, adaptive thresholding, morphological operations, sharpening, contrast/brightness enhancement
        Output Directory: {output_dir}
        Processed Images: Saved both original and processed images
        Text Length: {len(extracted_text)} characters
        Parser Version: JPGTextParser v1.0 (Enhanced)
        === END METADATA ===

        === EXTRACTED TEXT CONTENT ===
        """
        
        # Combine metadata header with extracted text
        final_content = metadata_header + extracted_text + "\n\n=== END DOCUMENT ==="
        
        # Save the extracted text with original filename and metadata
        text_file_path = os.path.join(output_dir, f"{filename_base}.txt")
        try:
            with open(text_file_path, 'w', encoding='utf-8') as f:
                f.write(final_content)
            logger.info(f"Saved extracted text with metadata to: {text_file_path}")
        except Exception as e:
            logger.error(f"Failed to save text file: {e}")
            return {
                "jpg_path": jpg_path,
                "filename": original_filename,
                "error": f"Failed to save text file: {e}",
                "success": False
            }
        
        # Save extraction method info (enhanced)
        info_file_path = os.path.join(output_dir, f"{filename_base}_info.txt")
        try:
            with open(info_file_path, 'w', encoding='utf-8') as f:
                f.write(f"=== PROCESSING INFORMATION ===\n")
                f.write(f"Original JPG: {jpg_path}\n")
                f.write(f"Original filename: {original_filename}\n")
                f.write(f"File size: {file_stats.st_size} bytes\n")
                f.write(f"File modified: {datetime.datetime.fromtimestamp(file_stats.st_mtime).isoformat()}\n")
                f.write(f"Processing timestamp: {processing_timestamp}\n")
                f.write(f"Extraction method: Enhanced OCR (Tesseract)\n")
                f.write(f"Image preprocessing: Advanced multi-step preprocessing pipeline\n")
                f.write(f"OCR configuration: PSM 6 with custom character whitelist\n")
                f.write(f"Text length: {len(extracted_text)} characters\n")
                f.write(f"Processing: Optimized for poor quality handwritten scanned images\n")
                f.write(f"Features: Gaussian blur, adaptive thresholding, morphological operations, sharpening, contrast enhancement\n")
                f.write(f"Parser version: JPGTextParser v1.0 (Enhanced)\n")
                f.write(f"Output file: {text_file_path}\n")
                f.write(f"Processed images: Both original and processed images saved\n")
                if image_files:
                    f.write(f"Image files saved: {', '.join(image_files)}\n")
            logger.info(f"Saved processing info to: {info_file_path}")
        except Exception as e:
            logger.warning(f"Failed to save info file: {e}")
        
        result = {
            "jpg_path": jpg_path,
            "filename": original_filename,
            "filename_base": filename_base,
            "text_file": text_file_path,
            "info_file": info_file_path,
            "image_files": image_files,
            "extraction_method": "Enhanced OCR",
            "text_length": len(extracted_text),
            "file_size": file_stats.st_size,
            "processing_timestamp": processing_timestamp,
            "success": True
        }
        
        logger.info(f"Successfully processed {original_filename}")
        logger.info(f"Text file: {text_file_path}")
        logger.info(f"Text length: {len(extracted_text)} characters")
        logger.info(f"Processed images saved: {len(image_files)} files (original + processed)")
        logger.info(f"Image files: {', '.join(image_files)}")
        
        return result


def parse_multiple_jpgs(jpg_directory: str, output_dir: str = "test-parsed") -> List[Dict]:
    """
    Parse multiple JPG files using enhanced OCR and save their text content.
    Preserves original JPG filenames.
    
    Args:
        jpg_directory (str): Directory containing JPG files
        output_dir (str): Directory to save parsed text files
        
    Returns:
        List[Dict]: Results for each processed JPG
    """
    parser = JPGTextParser()
    results = []
    
    if not os.path.exists(jpg_directory):
        logger.error(f"Directory not found: {jpg_directory}")
        return results
    
    # Find all JPG files (including JPEG extensions)
    jpg_files = [f for f in os.listdir(jpg_directory) if f.lower().endswith(('.jpg', '.jpeg'))]
    
    if not jpg_files:
        logger.warning(f"No JPG files found in {jpg_directory}")
        return results
    
    logger.info(f"Found {len(jpg_files)} JPG files to process with enhanced OCR")
    logger.info("Note: Processing scanned images with advanced preprocessing - this may take additional time but should provide better results")
    
    for i, jpg_file in enumerate(jpg_files, 1):
        jpg_path = os.path.join(jpg_directory, jpg_file)
        logger.info(f"\n=== Processing {i}/{len(jpg_files)}: {jpg_file} ===")
        
        try:
            result = parser.parse_and_save(jpg_path, output_dir)
            results.append(result)
            
            if result.get("success"):
                logger.info(f"✅ Successfully processed: {jpg_file}")
            else:
                logger.warning(f"⚠️ Failed to process: {jpg_file} - {result.get('error', 'Unknown error')}")
                
        except Exception as e:
            logger.error(f"❌ Error processing {jpg_file}: {e}")
            results.append({
                "jpg_path": jpg_path,
                "filename": jpg_file,
                "error": str(e),
                "success": False
            })
    
    # Summary
    successful = sum(1 for r in results if r.get("success"))
    failed = len(results) - successful
    
    logger.info(f"\n=== Enhanced OCR Processing Summary ===")
    logger.info(f"Total files: {len(jpg_files)}")
    logger.info(f"Successfully processed: {successful}")
    logger.info(f"Failed: {failed}")
    logger.info(f"Enhancement features: Advanced image preprocessing, optimized OCR configuration")
    logger.info(f"Output: Text files, processing info, and processed images (original + processed) saved to {output_dir}")
    
    return results
