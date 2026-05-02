import streamlit as st
import os
from chain import build_workflow, render_markdown

st.set_page_config(layout="wide")

st.title("📄 Detailed Diagnostic Report (DDR) Generator")
st.markdown("Upload the inspection and thermal PDF reports to generate a comprehensive diagnostic analysis.")

# --- 1. File Upload ---
st.sidebar.header("Upload Reports")
inspection_pdf = st.sidebar.file_uploader("Upload Inspection PDF", type="pdf")
thermal_pdf = st.sidebar.file_uploader("Upload Thermal PDF", type="pdf")

if st.sidebar.button("Generate Report", type="primary"):
    if inspection_pdf and thermal_pdf:
        with st.spinner("Generating report... This may take a few minutes."):
            # Save uploaded files to a temporary directory
            temp_dir = "temp"
            if not os.path.exists(temp_dir):
                os.makedirs(temp_dir)

            inspection_pdf_path = os.path.join(temp_dir, inspection_pdf.name)
            thermal_pdf_path = os.path.join(temp_dir, thermal_pdf.name)

            with open(inspection_pdf_path, "wb") as f:
                f.write(inspection_pdf.getbuffer())
            with open(thermal_pdf_path, "wb") as f:
                f.write(thermal_pdf.getbuffer())

            # --- 2. Run LangGraph Workflow ---
            initial_state = {
                "inspection_pdf": inspection_pdf_path,
                "thermal_pdf": thermal_pdf_path,
                "inspection_text": "",
                "thermal_text": "",
                "image_bank": {},
                "report_data": {}
            }

            try:
                app = build_workflow()
                final_state = app.invoke(initial_state)

                # --- 3. Render Output ---
                if final_state.get("report_data"):
                    output_md_file = "Final_DDR.md"
                    render_markdown(final_state["report_data"], final_state["image_bank"], output_md_file)
                    
                    with open(output_md_file, "r", encoding="utf-8") as f:
                        report_content = f.read()
                    
                    st.success("Report generated successfully!")
                    st.markdown(report_content, unsafe_allow_html=True)

                else:
                    st.error("Pipeline failed to generate report data. Please check the logs.")

            except FileNotFoundError as e:
                st.error(f"Error: {e}. Make sure the PDF files are in the correct path.")
            except Exception as e:
                st.error(f"An unexpected error occurred: {e}")

    else:
        st.sidebar.warning("Please upload both PDF files to proceed.")
