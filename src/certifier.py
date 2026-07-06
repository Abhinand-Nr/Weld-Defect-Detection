import os
import cv2
import numpy as np
from ultralytics import YOLO
from fpdf import FPDF

class WeldQualityCertifier:
    """
    Automated Quality Certification Engine.
    Translates raw YOLO bounding box predictions into actionable
    industrial pass/fail grades and exports PDF quality certificates.
    """
    
    def __init__(self, model_path, confidence_threshold=0.25):
        """
        Inputs:
            model_path (str): Path to trained YOLO weights (.pt).
            confidence_threshold (float): Minimum confidence to consider a defect.
        """
        self.model = YOLO(model_path)
        self.conf_threshold = confidence_threshold
        # Defect classes matching the mapping
        self.classes = {
            0: "crack",
            1: "porosity",
            2: "undercut",
            3: "burn_through",
            4: "spatter",
            5: "overlap",
            6: "lack_of_fusion",
            7: "slag_inclusion"
        }
        
    def analyze_weld(self, image_path):
        """
        Analyzes a single weld image, applies industrial safety logic,
        and returns a detailed defect report and annotated image.
        
        Input:
            image_path (str): Path to the weld image.
            
        Outputs:
            dict: Structured report containing Pass/Fail status, defect counts, and details.
            numpy.ndarray: Annotated BGR image showing detections.
        """
        # Load image
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {image_path}")
            
        h, w, c = img.shape
        img_area = w * h
        
        # Run YOLO Inference
        results = self.model.predict(img, conf=self.conf_threshold, verbose=False)[0]
        
        # Parse detections
        defects = []
        defect_counts = {name: 0 for name in self.classes.values()}
        
        # Draw annotation layer
        annotated_img = img.copy()
        
        # Color palette for defect classes (BGR format)
        colors = {
            "crack": (0, 0, 255),          # Red (CRITICAL)
            "porosity": (255, 128, 0),     # Orange
            "undercut": (0, 255, 255),     # Yellow
            "burn_through": (0, 0, 128),   # Dark Red (CRITICAL)
            "spatter": (128, 128, 128),    # Grey (Cosmetic)
            "overlap": (255, 0, 255),      # Magenta
            "lack_of_fusion": (0, 0, 160), # Maroon (CRITICAL)
            "slag_inclusion": (0, 128, 255)# Amber
        }
        
        for box in results.boxes:
            coords = box.xyxy[0].cpu().numpy() # [x1, y1, x2, y2]
            conf = float(box.conf[0].cpu().numpy())
            class_id = int(box.cls[0].cpu().numpy())
            class_name = self.classes[class_id]
            
            x1, y1, x2, y2 = map(int, coords)
            box_w = x2 - x1
            box_h = y2 - y1
            box_area = box_w * box_h
            area_pct = (box_area / img_area) * 100
            
            defect_entry = {
                "class": class_name,
                "confidence": conf,
                "bbox": [x1, y1, x2, y2],
                "dimensions": (box_w, box_h),
                "area_pixels": box_area,
                "area_percentage": area_pct
            }
            
            defects.append(defect_entry)
            defect_counts[class_name] += 1
            
            # Draw bbox and label
            color = colors.get(class_name, (0, 255, 0))
            cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, 2)
            label = f"{class_name} {conf:.2f}"
            cv2.putText(annotated_img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
        # --- INDUSTRIAL SAFETY LOGIC (PASS/FAIL GRADING) ---
        decision = "PASS"
        reasons = []
        
        # 1. Zero-Tolerance for Cracks
        if defect_counts["crack"] > 0:
            decision = "FAIL"
            reasons.append(f"Critical Defect: {defect_counts['crack']} Crack(s) detected. Cracks compromise structural integrity.")
            
        # 2. Zero-Tolerance for Lack of Fusion
        if defect_counts["lack_of_fusion"] > 0:
            decision = "FAIL"
            reasons.append(f"Critical Defect: {defect_counts['lack_of_fusion']} Lack of Fusion detected. Parent metals are not bonded.")

        # 3. Zero-Tolerance for Burn Through
        if defect_counts["burn_through"] > 0:
            decision = "FAIL"
            reasons.append(f"Critical Defect: {defect_counts['burn_through']} Burn-through hole(s) detected. Metal melted completely.")

        # 4. Porosity Cumulative Area Limit (Max 1.0% of total weld area)
        porosity_defects = [d for d in defects if d["class"] == "porosity"]
        total_porosity_area = sum(d["area_percentage"] for d in porosity_defects)
        if total_porosity_area > 1.0:
            decision = "FAIL"
            reasons.append(f"Cumulative Porosity area ({total_porosity_area:.2f}%) exceeds the industrial safety limit of 1.0%.")
            
        # 5. Dimension Limit for Undercut, Slag, or Overlap (Max 15% of image width/height)
        for d in defects:
            if d["class"] in ["undercut", "slag_inclusion", "overlap"]:
                dw, dh = d["dimensions"]
                if dw > (w * 0.15) or dh > (h * 0.15):
                    decision = "FAIL"
                    reasons.append(f"Defect '{d['class']}' size exceeds 15% of weld boundary dimensions.")
                    break # Trigger once
                    
        # 6. Spatter Density Warning
        if defect_counts["spatter"] > 5:
            reasons.append(f"Note: High Spatter count ({defect_counts['spatter']}). Requires mechanical cleaning.")
            
        report = {
            "image_name": os.path.basename(image_path),
            "dimensions": (w, h),
            "total_defects": len(defects),
            "defect_counts": defect_counts,
            "defects_list": defects,
            "status": decision,
            "reasons": reasons
        }
        
        return report, annotated_img

    def generate_pdf_report(self, report, annotated_img_path, output_pdf_path):
        """
        Generates a professional PDF weld certificate showing results.
        """
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Helvetica", size=12)
        
        # 1. Header block
        pdf.set_font("Helvetica", style="B", size=18)
        pdf.cell(200, 10, txt="WELD DEFECT DETECTION & QUALITY CERTIFICATE", ln=True, align="C")
        pdf.set_font("Helvetica", size=10)
        pdf.cell(200, 10, txt="Automated Quality Assurance Inspection System", ln=True, align="C")
        pdf.line(10, 32, 200, 32)
        pdf.ln(10)
        
        # 2. Metadata
        pdf.set_font("Helvetica", style="B", size=12)
        pdf.cell(100, 8, txt=f"Weld File ID: {report['image_name']}", ln=False)
        pdf.cell(100, 8, txt=f"Resolution: {report['dimensions'][0]} x {report['dimensions'][1]} px", ln=True)
        pdf.ln(5)
        
        # 3. Status Box (Green for Pass, Red for Fail)
        status = report["status"]
        if status == "PASS":
            pdf.set_fill_color(200, 240, 200) # light green
            pdf.set_text_color(0, 100, 0)
        else:
            pdf.set_fill_color(240, 200, 200) # light red
            pdf.set_text_color(150, 0, 0)
            
        pdf.set_font("Helvetica", style="B", size=16)
        pdf.cell(190, 12, txt=f"INSPECTION RESULTS: {status}", border=1, ln=True, align="C", fill=True)
        pdf.set_text_color(0, 0, 0)
        pdf.ln(5)
        
        # 4. Reasons for failure
        if report["reasons"]:
            pdf.set_font("Helvetica", style="B", size=10)
            pdf.cell(190, 6, txt="Failure Details & Comments:", ln=True)
            pdf.set_font("Helvetica", size=9)
            for r in report["reasons"]:
                pdf.multi_cell(190, 5, txt=f"- {r}")
            pdf.ln(5)
            
        # 5. Defect Summary Table
        pdf.set_font("Helvetica", style="B", size=10)
        pdf.cell(190, 6, txt="Defect Class Summary Table:", ln=True)
        pdf.ln(2)
        
        # Table Header
        pdf.set_fill_color(230, 230, 230)
        pdf.cell(45, 6, "Defect Class", border=1, fill=True)
        pdf.cell(30, 6, "Instance Count", border=1, fill=True)
        pdf.cell(45, 6, "Critical Severity", border=1, fill=True)
        pdf.cell(70, 6, "Standard Compliance", border=1, fill=True, ln=True)
        
        pdf.set_font("Helvetica", size=9)
        for d_class, count in report["defect_counts"].items():
            # Flag criticality
            criticality = "Medium"
            compliance = "Acceptable"
            if d_class in ["crack", "lack_of_fusion", "burn_through"]:
                criticality = "CRITICAL"
                compliance = "Zero-Tolerance Fail" if count > 0 else "Compliant"
            elif d_class == "spatter":
                criticality = "Low"
                compliance = "Needs Cleaning" if count > 5 else "Compliant"
            else:
                compliance = "Fail if > 15% Size"
                
            pdf.cell(45, 6, d_class, border=1)
            pdf.cell(30, 6, str(count), border=1)
            pdf.cell(45, 6, criticality, border=1)
            pdf.cell(70, 6, compliance, border=1, ln=True)
            
        pdf.ln(10)
        
        # 6. Embed annotated image
        pdf.set_font("Helvetica", style="B", size=10)
        pdf.cell(190, 6, txt="Annotated Weld Visual Layer:", ln=True)
        pdf.ln(2)
        
        # Embed resized image (100mm width, keeping aspect ratio)
        # We write it to a temporary path, embed it, then the FPDF clean handles it
        pdf.image(annotated_img_path, x=15, y=pdf.get_y(), w=120)
        
        # Save output
        pdf.output(output_pdf_path)
        print(f"Generated PDF Weld Quality Certificate: {output_pdf_path}")

if __name__ == "__main__":
    # Test certifier locally using an image from validation split
    # Note: Replace paths when training finishes
    MODEL_PATH = r"c:\Users\abhin\OneDrive\Documents\Summer Internship\runs\detect\runs\detect\weld_defect_run\weights\best.pt"
    TEST_IMAGE = r"c:\Users\abhin\OneDrive\Documents\Summer Internship\weld_defect_detection\data\processed\images\val\20260502_124240.jpg"
    
    if os.path.exists(MODEL_PATH) and os.path.exists(TEST_IMAGE):
        certifier = WeldQualityCertifier(MODEL_PATH)
        report, annotated_img = certifier.analyze_weld(TEST_IMAGE)
        
        # Save temporary annotated image
        os.makedirs("scratch", exist_ok=True)
        annotated_path = "scratch/temp_annotated.jpg"
        cv2.imwrite(annotated_path, annotated_img)
        
        # Generate Certificate
        certifier.generate_pdf_report(report, annotated_path, "scratch/weld_quality_certificate.pdf")
    else:
        print("Model or test image not found. Skipping local verification.")
