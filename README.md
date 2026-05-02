# Detailed Diagnostic Report (DDR) Generator

A powerful web application built with Streamlit, LangGraph, and Google's Gemini 2.5 Flash that automatically generates comprehensive diagnostic reports by analyzing physical inspection and thermal imaging PDFs.

## Features

- **Document Parsing:** Automatically extracts text and cleans/deduplicates images from provided PDF reports.
- **AI-Powered Analysis:** Utilizes Gemini 2.5 Flash (Vision) to correctly match physical images with their corresponding thermal scans.
- **Visual Guardrails:** Ensures correct categorization of images (e.g., preventing bathroom photos from being associated with living spaces).
- **Automated Report Generation:** Synthesizes the extracted findings into a well-structured Markdown report, complete with matched physical and thermal image side-by-side comparisons, root cause analysis, severity assessment, and recommended actions.

## Prerequisites

- Python 3.8+
- A valid Google Gemini API Key

## Setup & Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/jagrut25/Applied_AI_Builder.git
   cd Applied_AI_Builder
   ```

2. **Install the required dependencies:**
   Make sure to install the following Python packages:
   ```bash
   pip install streamlit langchain-google-genai langgraph pymupdf pydantic python-dotenv
   ```

3. **Configure Environment Variables:**
   Create a `.env` file in the project's root directory and add your Gemini API key:
   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   ```
   *(Alternatively, you can use `GOOGLE_API_KEY`)*

## Usage

Start the Streamlit application by running the following command in your terminal:

```bash
streamlit run app.py
```

1. Open the provided local URL in your web browser.
2. In the sidebar, upload your **Inspection PDF** and **Thermal PDF**.
3. Click **Generate Report**.
4. The application will process the PDFs, run the AI workflow, and display the final markdown report along with in-line images on the screen. It also saves a copy locally as `Final_DDR.md`.

## Project Structure

- `app.py`: The Streamlit web interface handling file uploads and displaying results.
- `chain.py`: The core logic containing the LangGraph pipeline, PyMuPDF extraction, and the Gemini structured output generation.
- `.env`: Environment variables (API keys).
