import os
import sys
import json
import base64
import hashlib
import fitz  # PyMuPDF
from typing import List, Dict, Any, TypedDict
from pydantic import BaseModel, Field
from dotenv import load_dotenv
load_dotenv()
# LangChain & LangGraph Imports
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END

# ==========================================
# 1. SCHEMA DEFINITION (Strict Minimums Enforced)
# ==========================================

class ImagePair(BaseModel):
    physical_image_id: str = Field(description="Exact ID of the physical image provided (e.g., 'INSPECT_1').")
    physical_caption: str = Field(description="Caption for this physical image (e.g., 'Photo 58').")
    thermal_image_id: str = Field(description="Exact ID of the matching thermal image. If missing, write 'Not Available'.")
    thermal_caption: str = Field(description="Caption for the thermal image. If missing, write 'Not Available'.")

class AreaObservation(BaseModel):
    area_name: str = Field(description="Name of the area (e.g., 'Hall', 'Master Bedroom', 'Common Bathroom').")
    observation_summary: str = Field(description="Clear description of the physical issue.")
    thermal_findings: str = Field(description="Correlated thermal data. If missing, write 'Not Available'.")
    
    # ENFORCED QUOTAS: Using min_length and max_length natively locks the AI's output
    matched_image_pairs: List[ImagePair] = Field(
        description="Select 2 to 3 perfectly matched image pairs for this area. VISUALLY VERIFY the image contents match the area (e.g. do not put a toilet in the Hall).",
        min_length=2,
        max_length=4
    )

class SeverityAssessment(BaseModel):
    level: str
    reasoning: str

class DDRReport(BaseModel):
    property_issue_summary: str
    area_wise_observations: List[AreaObservation] = Field(
        description="MUST include EVERY single area/room mentioned in the inspection report. Ensure no rooms are skipped."
    )
    probable_root_cause: str
    severity_assessment: SeverityAssessment
    recommended_actions: List[str]
    missing_or_unclear_information: List[str]

# ==========================================
# 2. LANGGRAPH STATE DEFINITION
# ==========================================

class PipelineState(TypedDict):
    inspection_pdf: str
    thermal_pdf: str
    inspection_text: str
    thermal_text: str
    image_bank: Dict[str, Any]
    report_data: Dict[str, Any]

# ==========================================
# 3. GRAPH NODES
# ==========================================

def extract_documents_node(state: PipelineState) -> PipelineState:
    """NODE 1: PyMuPDF Extraction. Mathematical cleaning without dropping valid images."""
    print("\n[Node 1: Extracting documents & hashing images...]")
    
    def extract_all_clean_images(pdf_path: str, prefix: str):
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"Could not find {pdf_path}")

        doc = fitz.open(pdf_path)
        full_text, clean_images, seen_hashes = "", {}, set()
        img_counter = 1

        for page in doc:
            full_text += page.get_text("text") + "\n"
            for img in page.get_images(full=True):
                base_img = doc.extract_image(img[0])
                img_bytes = base_img["image"]
                
                # Filter UI artifacts < 15KB
                if len(img_bytes) < 15000:
                    continue
                    
                # MD5 Deduplication
                img_hash = hashlib.md5(img_bytes).hexdigest()
                if img_hash in seen_hashes:
                    continue
                    
                seen_hashes.add(img_hash)
                img_id = f"{prefix}_{img_counter}"
                clean_images[img_id] = {
                    "mime_type": f"image/{base_img['ext']}",
                    "bytes": img_bytes,
                }
                img_counter += 1
                
        return full_text, clean_images

    # Process both PDFs
    ins_text, inspect_imgs = extract_all_clean_images(state["inspection_pdf"], "INSPECT")
    thm_text, thermal_imgs = extract_all_clean_images(state["thermal_pdf"], "THERMAL")
    
    combined_image_bank = {**inspect_imgs, **thermal_imgs}
    print(f" -> Successfully mapped {len(combined_image_bank)} unique images to IDs.")
    
    return {
        "inspection_text": ins_text,
        "thermal_text": thm_text,
        "image_bank": combined_image_bank
    }

def gemini_generation_node(state: PipelineState) -> PipelineState:
    """NODE 2: Gemini 2.5 Flash with Visual Guardrails."""
    print("\n[Node 2: Gemini Vision Analysis (gemini-2.5-flash)...]")
    
    if not os.environ.get("GOOGLE_API_KEY") and os.environ.get("GEMINI_API_KEY"):
        os.environ["GOOGLE_API_KEY"] = os.environ.get("GEMINI_API_KEY")
        
    if not os.environ.get("GOOGLE_API_KEY"):
        raise ValueError("GOOGLE_API_KEY environment variable is not set.")
    
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.0, 
        max_retries=3
    )
    
    # The schema now enforces the min/max limits
    structured_llm = llm.with_structured_output(DDRReport)
    
    system_msg = SystemMessage(content="""
    You are an expert diagnostic engineer synthesizing a DDR Report.
    
    CRITICAL INSTRUCTIONS:
    1. EXHAUSTIVE AREAS: Comb the text and create an AreaObservation for EVERY room mentioned (e.g. Hall, Master Bedroom, Common Bathroom, Balcony, Parking, etc). DO NOT skip any.
    2. STRICT QUOTAS: You MUST provide 2 to 3 image pairs per area. 
    3. VISUAL GUARDRAILS: Visually inspect the images before mapping them! 
       - If an image shows a toilet, sink, or bathroom tiles, it belongs in a Bathroom. DO NOT map it to the Hall.
       - If an image shows outdoor pavement or cars, it belongs in Parking.
    4. NO DUPLICATES: NEVER use the same `INSPECT_X` or `THERMAL_Y` ID more than once in the entire report.
    """)
    
    user_content = [
        {"type": "text", "text": "Analyze the reports. Adhere to the visual guardrails to prevent mapping bathroom photos to halls. Guarantee 2-3 images per section."},
        {"type": "text", "text": f"\n--- INSPECTION REPORT TEXT ---\n{state['inspection_text']}"},
        {"type": "text", "text": f"\n--- THERMAL REPORT TEXT ---\n{state['thermal_text']}"},
        {"type": "text", "text": "\n--- PROVIDED IMAGES ---\n"}
    ]
    
    for img_id, img_data in state["image_bank"].items():
        user_content.append({"type": "text", "text": f"Image ID: {img_id}"})
        b64_str = base64.b64encode(img_data["bytes"]).decode("utf-8")
        user_content.append({
            "type": "image_url",
            "image_url": {"url": f"data:{img_data['mime_type']};base64,{b64_str}"}
        })
        
    human_msg = HumanMessage(content=user_content)
    print(" -> Awaiting Gemini 2.5 Flash inference... (Enforcing strict 2-3 image quotas)")
    
    try:
        report_pydantic = structured_llm.invoke([system_msg, human_msg])
        report_data = report_pydantic.model_dump()
    except Exception as e:
        print(f"Error during Gemini generation: {e}")
        report_data = {}
        
    return {"report_data": report_data}

# ==========================================
# 4. BUILD LANGGRAPH WORKFLOW
# ==========================================

def build_workflow():
    workflow = StateGraph(PipelineState)
    workflow.add_node("extract", extract_documents_node)
    workflow.add_node("generate", gemini_generation_node)
    
    workflow.add_edge(START, "extract")
    workflow.add_edge("extract", "generate")
    workflow.add_edge("generate", END)
    
    return workflow.compile()

# ==========================================
# 5. MARKDOWN RENDERER
# ==========================================

def render_markdown(ddr_data: dict, image_bank: dict, output_file: str = "Final_DDR.md"):
    print("\n[Rendering final Markdown document...]")
    md = "# Detailed Diagnostic Report (DDR)\n\n"
    md += f"**Summary**: {ddr_data.get('property_issue_summary', 'Not Available')}\n\n"
    
    md += "## Area-wise Observations\n"
    for obs in ddr_data.get('area_wise_observations', []):
        md += f"### {obs['area_name']}\n"
        md += f"**Observation**: {obs['observation_summary']}\n\n"
        md += f"**Thermal Findings**: {obs['thermal_findings']}\n\n"
        
        if obs.get('matched_image_pairs'):
            md += "#### Representative Scans\n"
            md += "<table style='width:100%; border:none; border-collapse: collapse;'>\n"
            for pair in obs['matched_image_pairs']:
                p_id = pair.get('physical_image_id', '')
                t_id = pair.get('thermal_image_id', '')
                
                md += "  <tr>\n"
                
                # --- Left Column: Physical ---
                md += f"    <td style='width:50%; text-align:center; padding: 10px; vertical-align: middle;'>\n"
                if p_id in image_bank:
                    b64_p = base64.b64encode(image_bank[p_id]['bytes']).decode('utf-8')
                    mime_p = image_bank[p_id]['mime_type']
                    md += f"      <img src='data:{mime_p};base64,{b64_p}' width='60%' style='border-radius: 4px;'/><br>\n"
                    md += f"      <p style='font-size: 16px; font-weight: normal; margin-top: 8px;'><i>{pair.get('physical_caption', '')}</i></p>\n"
                else:
                    md += f"      <i>Image Not Available</i>\n"
                md += f"    </td>\n"
                
                # --- Right Column: Thermal ---
                md += f"    <td style='width:50%; text-align:center; padding: 10px; vertical-align: middle;'>\n"
                if t_id.lower() == 'not available' or t_id not in image_bank:
                    md += f"      <div style='padding: 40px; background-color: #f0f0f0; border-radius: 4px; color: #666;'>\n"
                    md += f"        <i>Thermal Scan Not Available</i>\n"
                    md += f"      </div>\n"
                else:
                    b64_t = base64.b64encode(image_bank[t_id]['bytes']).decode('utf-8')
                    mime_t = image_bank[t_id]['mime_type']
                    md += f"      <img src='data:{mime_t};base64,{b64_t}' width='60%' style='border-radius: 4px;'/><br>\n"
                    md += f"      <p style='font-size: 16px; font-weight: normal; margin-top: 8px;'><i>{pair.get('thermal_caption', '')}</i></p>\n"
                md += f"    </td>\n  </tr>\n"
            md += "</table>\n<br>\n"
        md += "---\n\n"
        
    md += "## Probable Root Cause\n"
    md += f"{ddr_data.get('probable_root_cause', 'Not Available')}\n\n"
    md += "## Severity Assessment\n"
    md += f"**Level**: {ddr_data.get('severity_assessment', {}).get('level', 'Not Available')}\n"
    md += f"**Reasoning**: {ddr_data.get('severity_assessment', {}).get('reasoning', 'Not Available')}\n\n"
    md += "## Recommended Actions\n"
    for action in ddr_data.get('recommended_actions', []):
        md += f"- {action}\n"
    md += "\n"
    md += "## Missing or Unclear Information\n"
    for info in ddr_data.get('missing_or_unclear_information', []):
        md += f"- {info}\n"
    
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(md)
    print(f"✅ Success! Report generated at {output_file}.")

# ==========================================
# 6. EXECUTION
# ==========================================

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python chain.py <inspection_pdf> <thermal_pdf>")
        sys.exit(1)
        
    initial_state = {
        "inspection_pdf": sys.argv[1],
        "thermal_pdf": sys.argv[2],
        "inspection_text": "",
        "thermal_text": "",
        "image_bank": {},
        "report_data": {}
    }
    
    app = build_workflow()
    final_state = app.invoke(initial_state)
    
    if final_state.get("report_data"):
        render_markdown(final_state["report_data"], final_state["image_bank"])
    else:
        print("Pipeline failed to generate report data.")