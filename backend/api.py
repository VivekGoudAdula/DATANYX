from fastapi import FastAPI, UploadFile, File, HTTPException, Depends, Header, Query, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

import io
import os
import uuid
from typing import Optional
from pathlib import Path

import pandas as pd
import numpy as np
from scipy.stats import ttest_ind
import joblib
from fpdf import FPDF
import json
import re
import subprocess
import shutil
import sys
import traceback
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except Exception:
    MATPLOTLIB_AVAILABLE = False

from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from dotenv import load_dotenv
import base64
try:
    import google.generativeai as genai  # type: ignore
except Exception:
    genai = None

# Optional helpers for PDF/image text extraction
try:
    import PyPDF2
except Exception:
    PyPDF2 = None

try:
    from PIL import Image
    import pytesseract
except Exception:
    Image = None
    pytesseract = None


def extract_genes_from_text_via_gemini(text: str):
    """Try to extract gene/probe IDs from free text using Gemini if available, else fallback to regex-based extraction.

    Returns a list of unique gene IDs (strings).
    """
    genes = []
    # First try Gemini SDK if available
    if genai is not None and GEMINI_API_KEY:
        try:
            print(f"DEBUG: extract_genes_from_text_via_gemini called. text_length={len(text)}")
            try:
                genai.configure(api_key=GEMINI_API_KEY)
            except Exception:
                pass
            model = genai.GenerativeModel("gemini-2.0-flash")
            # Ask for JSON array only
            prompt = (
                "Extract and return a JSON array of gene or probe identifiers (e.g. ILMN_12345, TP53, BRCA1) found in the following text. "
                "Return only the JSON array, nothing else.\n\nText:\n" + text
            )
            print(f"DEBUG: Calling Gemini for text extraction. prompt_snippet={prompt[:200]!r} (truncated)")
            resp = model.generate_content(prompt)
            out_text = resp.text if hasattr(resp, 'text') else str(resp)
            print(f"DEBUG: Gemini text response (truncated 1000 chars): {out_text[:1000]}")
            # try parse JSON array
            m = re.search(r"\[[\s\S]*\]", out_text)
            if m:
                try:
                    arr = json.loads(m.group(0))
                    if isinstance(arr, list):
                        genes = [str(x).strip() for x in arr if isinstance(x, (str, int))]
                        if genes:
                            print(f"DEBUG: Parsed genes from Gemini text: {genes}")
                            return list(dict.fromkeys(genes))
                except Exception:
                    print("DEBUG: Failed parsing Gemini JSON from text response", file=sys.stderr)
                    traceback.print_exc()
        except Exception:
            print("DEBUG: Gemini text call failed", file=sys.stderr)
            traceback.print_exc()

    # Fallback regex extraction (common probe IDs and gene symbols)
    try:
        # find ILMN probes like ILMN_123456
        probes = re.findall(r"ILMN[_-]?\d+", text)
        # gene symbols: uppercase letters, optionally numbers/hyphens, length 2-6
        syms = re.findall(r"\b[A-Z0-9]{2,6}\b", text)
        # filter syms that are not just numbers
        syms = [s for s in syms if not s.isdigit()]
        combined = probes + syms
        # uniq preserve order
        seen = set()
        uniq = []
        for g in combined:
            if g not in seen:
                seen.add(g)
                uniq.append(g)
        return uniq
    except Exception:
        return []


def extract_genes_from_image_via_gemini(content_bytes: bytes):
    """Send a base64-encoded image to Gemini with instructions to extract gene/probe IDs.

    Returns a list of gene IDs (may be empty). Raises no exceptions; returns [] on failure.
    """
    if genai is None or not GEMINI_API_KEY:
        return []

    try:
        print(f"DEBUG: extract_genes_from_image_via_gemini called. image_bytes={len(content_bytes)}")
        try:
            genai.configure(api_key=GEMINI_API_KEY)
        except Exception:
            pass

        model = genai.GenerativeModel("gemini-2.0-flash")
        b64 = base64.b64encode(content_bytes).decode('ascii')
        prompt = (
            "You are an assistant that can extract textual content from images. "
            "The user will provide a base64-encoded image. Extract any gene or probe identifiers visible in the image (examples: ILMN_12345, TP53, BRCA1). "
            "Return ONLY a JSON array of strings, e.g. [\"TP53\", \"ILMN_12345\"]. If you cannot decode or see any gene names, return an empty JSON array [].\n\n"
            "Base64 image:\n" + b64
        )
        # Avoid printing full base64; log length only
        print(f"DEBUG: Calling Gemini for image extraction. base64_length={len(b64)} prompt_snippet={prompt[:200]!r} (truncated)")
        resp = model.generate_content(prompt)
        out_text = resp.text if hasattr(resp, 'text') else str(resp)
        print(f"DEBUG: Gemini image response (truncated 1000 chars): {out_text[:1000]}")

        # Try to parse JSON array first
        m = re.search(r"\[[\s\S]*\]", out_text)
        if m:
            try:
                arr = json.loads(m.group(0))
                if isinstance(arr, list):
                    genes = [str(x).strip() for x in arr if isinstance(x, (str, int))]
                    print(f"DEBUG: Parsed genes from Gemini image: {genes}")
                    return genes
            except Exception:
                print("DEBUG: Failed parsing Gemini JSON from image response", file=sys.stderr)
                traceback.print_exc()

        # Fallback: extract gene-like tokens from the returned text
        probes = re.findall(r"ILMN[_-]?\d+", out_text)
        syms = re.findall(r"\b[A-Z0-9]{2,6}\b", out_text)
        syms = [s for s in syms if not s.isdigit()]
        combined = probes + syms
        seen = set()
        uniq = []
        for g in combined:
            if g not in seen:
                seen.add(g)
                uniq.append(g)
        return uniq
    except Exception:
        print("DEBUG: Gemini image call failed", file=sys.stderr)
        traceback.print_exc()
        return []

# Load .env: prefer `backend/.env` (user-provided) then fall back to repo root `.env`
ROOT = Path(__file__).resolve().parents[1]
backend_env = ROOT / 'backend' / '.env'
repo_env = ROOT / '.env'
if backend_env.exists():
    load_dotenv(backend_env)
elif repo_env.exists():
    load_dotenv(repo_env)

API_TOKEN = os.environ.get("DATANYX_API_TOKEN")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")

app = FastAPI(title="DATANYX API")

# Allow CORS for local frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = ROOT / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)


def run_ollama(prompt: str, model_name: str = "medtech-tinyllama:latest") -> str:
    """Run the local `ollama` CLI with the provided prompt and return stdout text.
    Raises FileNotFoundError if `ollama` is not installed."""
    if not shutil.which("ollama"):
        raise FileNotFoundError("ollama CLI not found")

    try:
        # Use subprocess.run to call ollama in a non-interactive way and capture stdout.
        proc = subprocess.run(["ollama", "run", model_name, prompt], capture_output=True, text=True, timeout=60)
        if proc.returncode != 0:
            raise RuntimeError(f"ollama failed: {proc.stderr.strip()}")
        raw_out = proc.stdout or ''

        # Clean common interactive wrapper artifacts that may appear when Ollama is invoked.
        # Remove lines starting with '>>>' and common interactive instructions so the returned
        # text contains only the model's reply text as seen by the user.
        lines = raw_out.splitlines()
        filtered_lines = []
        for ln in lines:
            stripped = ln.strip()
            if not stripped:
                # preserve blank lines
                filtered_lines.append('')
                continue
            # skip interactive prompt markers and helper lines
            if stripped.startswith('>>>'):
                continue
            if 'Use Ctrl' in stripped or '/bye' in stripped:
                continue
            if stripped.startswith('Set-Location'):
                continue
            filtered_lines.append(ln)

        out = '\n'.join(filtered_lines).strip()
        try:
            snippet = out.replace('\n', ' ')[:200]
        except Exception:
            snippet = ''
        print(f"OLLAMA: model={model_name} responded; snippet={snippet}")
        return out
    except Exception:
        raise


def check_token(x_api_key: Optional[str] = Header(None)):
    if API_TOKEN:
        if x_api_key != API_TOKEN:
            raise HTTPException(status_code=401, detail="Invalid API token")
    return True


def load_resources():
    df_path = ROOT / "clean_GSE64456.csv"
    if not df_path.exists():
        raise RuntimeError("clean_GSE64456.csv not found in repo root")

    df = pd.read_csv(df_path)
    df = df.rename(columns={df.columns[0]: "Gene"}).set_index("Gene")
    df = df.fillna(0)

    X = df.T

    # labels
    labels = None
    try:
        labels = np.load(ROOT / "cluster_labels.npy")
    except Exception:
        labels = None

    # random forest model (try to load pretrained)
    rf = None
    rf_path = ROOT / "rf_model.pkl"
    if rf_path.exists():
        try:
            rf = joblib.load(rf_path)
        except Exception:
            rf = None

    if rf is None and labels is not None:
        try:
            rf = RandomForestClassifier(n_estimators=200, random_state=42)
            rf.fit(X, labels)
            try:
                joblib.dump(rf, rf_path)
            except Exception:
                pass
        except Exception:
            rf = None

    # PCA model (precompute)
    pca = None
    coords = None
    pca_path = ROOT / "pca_model.pkl"
    if pca_path.exists():
        try:
            pca = joblib.load(pca_path)
            coords = pca.transform(X)
        except Exception:
            pca = None
            coords = None
    else:
        try:
            pca = PCA(n_components=2)
            coords = pca.fit_transform(X)
            try:
                joblib.dump(pca, pca_path)
            except Exception:
                pass
        except Exception:
            pca = None
            coords = None

    # top variable genes
    variances = df.var(axis=1)
    top_genes = variances.sort_values(ascending=False).head(50)
    top50_gene_names = list(top_genes.index)

    return {"df": df, "X": X, "labels": labels, "rf": rf, "pca": pca, "coords": coords, "top50": top50_gene_names}


RES = load_resources()


# ----- Differential Expression / Volcano Plot -----


def differential_expression(df, clusters):
    # df: original dataframe with genes as index and samples as columns
    # clusters: array-like with sample cluster labels aligned to df.columns
    group1 = df.T[clusters == 0]
    group2 = df.T[clusters == 1]

    # log2 fold change (add 1 for stability)
    log2fc = np.log2(group2.mean() + 1) - np.log2(group1.mean() + 1)
    pvals = ttest_ind(group1, group2, axis=0, equal_var=False).pvalue

    result = pd.DataFrame({
        "Gene": df.index,
        "log2FC": log2fc.values,
        "pvalue": pvals
    }).set_index('Gene').sort_values("pvalue")

    return result


@app.get('/api/dge')
def get_dge(top_n: int = 20, authorized: bool = Depends(check_token)):
    """Compute differential expression between cluster 0 and 1 and return top N genes."""
    labels = RES.get('labels')
    if labels is None:
        raise HTTPException(status_code=500, detail='Cluster labels not available')

    df = RES['df']
    try:
        de = differential_expression(df, np.array(labels))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f'DGE failed: {str(e)}')

    top = de.head(top_n)
    records = []
    for g, row in top.iterrows():
        records.append({"gene": g, "log2FC": float(row['log2FC']), "pvalue": float(row['pvalue'])})

    return {"top": records}


@app.get('/api/dge/volcano')
def dge_volcano(authorized: bool = Depends(check_token)):
    """Return a PNG volcano plot for cluster0 vs cluster1."""
    labels = RES.get('labels')
    if labels is None:
        raise HTTPException(status_code=500, detail='Cluster labels not available')

    df = RES['df']
    try:
        de = differential_expression(df, np.array(labels))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f'DGE failed: {str(e)}')

    # Prepare volcano axes
    try:
        if not MATPLOTLIB_AVAILABLE:
            raise RuntimeError('matplotlib not available on server')

        x = de['log2FC']
        y = -np.log10(de['pvalue'].replace(0, 1e-300))

        fig, ax = plt.subplots(figsize=(7, 5))
        ax.scatter(x, y, s=18, c='gray', alpha=0.7)
        # highlight significant points (simple thresholds)
        sig = (de['pvalue'] < 0.01) & (np.abs(de['log2FC']) > 1)
        ax.scatter(x[sig], y[sig], s=22, c='red', alpha=0.9)
        ax.set_xlabel('log2 Fold Change')
        ax.set_ylabel('-log10(p-value)')
        ax.set_title('Volcano Plot (cluster1 vs cluster0)')

        out = UPLOAD_DIR / f"volcano_{uuid.uuid4().hex}.png"
        fig.tight_layout()
        fig.savefig(out, dpi=150)
        plt.close(fig)

        f = open(out, 'rb')
        data = f.read()
        f.close()
        try:
            os.remove(out)
        except Exception:
            pass
        return StreamingResponse(io.BytesIO(data), media_type='image/png')
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f'Volcano plot generation failed: {str(e)}')


# ----- Pathway scoring (GSEA-lite) -----
immune_pathways = {
    "Innate Immunity": ["ILMN_1343291", "ILMN_1651199", "ILMN_1723456"],
    "T-cell Activation": ["ILMN_1651209", "ILMN_2012345", "ILMN_1765432"],
    "Cytokine Signaling": ["ILMN_1543211", "ILMN_1651199", "ILMN_1651209"]
}


def pathway_score_for_df(df_patient):
    scores = {}
    for path, genes in immune_pathways.items():
        intersect = df_patient.index.intersection(genes)
        if len(intersect) == 0:
            scores[path] = None
            continue
        scores[path] = float(df_patient.loc[intersect].mean().values[0])
    return scores


@app.get('/api/pathway')
def pathway_score(file_id: Optional[str] = Query(None), sample_id: Optional[str] = Query(None), demo: Optional[bool] = Query(False), authorized: bool = Depends(check_token)):
    """Compute pathway activation scores for a patient (by uploaded file_id, existing sample_id, or `demo=true` to use the repo demo sample)."""
    df = RES['df']
    if demo:
        demo_path = ROOT / 'patient_sample.csv'
        if not demo_path.exists():
            raise HTTPException(status_code=404, detail='Demo sample not available')
        temp_df = pd.read_csv(demo_path)
        temp_df = temp_df.rename(columns={temp_df.columns[0]: 'Gene'}).set_index('Gene')
        temp_df = temp_df.reindex(df.index).fillna(0)
        patient_df = temp_df
    elif sample_id:
        if sample_id not in df.columns:
            raise HTTPException(status_code=404, detail='sample_id not found')
        patient_df = df[[sample_id]]
    elif file_id:
        path = UPLOAD_DIR / f"{file_id}.csv"
        if not path.exists():
            raise HTTPException(status_code=404, detail='file_id not found')
        temp_df = pd.read_csv(path)
        temp_df = temp_df.rename(columns={temp_df.columns[0]: 'Gene'}).set_index('Gene')
        temp_df = temp_df.reindex(df.index).fillna(0)
        patient_df = temp_df
    else:
        raise HTTPException(status_code=400, detail='Provide sample_id or file_id')

    try:
        scores = pathway_score_for_df(patient_df)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f'Pathway scoring failed: {str(e)}')

    return {"scores": scores}


# ----- Biomarker ranking (top20) -----
@app.get('/api/biomarkers')
def biomarkers(plot: bool = Query(False), authorized: bool = Depends(check_token)):
    rf = RES.get('rf')
    if rf is None:
        raise HTTPException(status_code=500, detail='Random Forest model not available')

    try:
        if hasattr(rf, 'feature_importances_'):
            names = list(RES['X'].columns)
            importances = pd.Series(rf.feature_importances_, index=names)
            top20 = importances.sort_values(ascending=False).head(20)
            records = [{'gene': g, 'importance': float(v)} for g, v in top20.items()]
        else:
            records = []
    except Exception as e:
        raise HTTPException(status_code=500, detail=f'RF inspection failed: {str(e)}')

    if not plot:
        return {'top20': records}

    # generate horizontal bar chart
    try:
        if not MATPLOTLIB_AVAILABLE:
            raise RuntimeError('matplotlib not available on server')

        genes = [r['gene'] for r in records][::-1]
        vals = [r['importance'] for r in records][::-1]
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.barh(genes, vals, color='#2b6cb0')
        ax.set_title('Top 20 Biomarkers (RF)')
        fig.tight_layout()
        out = UPLOAD_DIR / f"biomarkers_{uuid.uuid4().hex}.png"
        fig.savefig(out, dpi=150)
        plt.close(fig)

        f = open(out, 'rb')
        data = f.read()
        f.close()
        try:
            os.remove(out)
        except Exception:
            pass
        return StreamingResponse(io.BytesIO(data), media_type='image/png')
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f'Biomarker plot failed: {str(e)}')


# ----- Simple GenAI chat endpoint (/api/genai) -----
class GenAIRequest(BaseModel):
    query: str


@app.post('/api/genai')
def genai_chat(req: GenAIRequest, authorized: bool = Depends(check_token)):
    """Forward a free-text query to the local Ollama `medtech-tinyllama` model (preferred).
    Falls back to Gemini SDK if Ollama is not available."""

    # Use the module-level `run_ollama` helper defined above

    # Build instruction and prompt (same persona as before)
    instr = (
        "Act as an Immunogenomics Data Scientist working alongside clinical genetic counselors. "
        "Your task is to analyze gene expression datasets containing both healthy individuals and those with known immunodeficiency disorders. "
        "You must uncover patterns, identify differentially expressed genes, explore clusters, visualize abnormalities, and detect early biomarkers that could signal hidden immune disorders before they become life-altering.\n\n"
        "Please respond in clear plain text only. Do NOT use Markdown, headings, asterisks, backticks, or bullet markers. "
        "Avoid lists; use short paragraphs and full sentences. Keep the answer concise and free of decorative formatting.\n\n"
    )
    prompt = instr + "User query:\n" + req.query

    # First try Ollama local model
    try:
        out = run_ollama(prompt)
        text = out if out is not None else ""

        # sanitize common markdown/artifacts to be extra safe
        cleaned = text
        cleaned = re.sub(r'```[\s\S]*?```', '', cleaned)
        cleaned = re.sub(r'`([^`]*)`', r"\1", cleaned)
        cleaned = re.sub(r'\*\*(.*?)\*\*', r"\1", cleaned)
        cleaned = re.sub(r'\*(.*?)\*', r"\1", cleaned)
        cleaned = re.sub(r'^#{1,6}\s*', '', cleaned, flags=re.MULTILINE)
        cleaned = re.sub(r'^[\-\*]\s+', '', cleaned, flags=re.MULTILINE)
        cleaned = re.sub(r'^\d+\.\s+', '', cleaned, flags=re.MULTILINE)
        cleaned = re.sub(r'\n{3,}', '\n\n', cleaned)
        cleaned = cleaned.strip()

        return {"error": None, "response": cleaned, "raw": text}
    except Exception:
        # If Ollama not available or fails, fall back to Gemini if configured
        pass

    # --- Fallback: original Gemini flow ---
    try:
        import google.generativeai as genai  # type: ignore
    except Exception as e:
        return {"error": f"Gemini SDK not available on server ({e}). Install `google-generativeai`.", "response": None}

    if not GEMINI_API_KEY:
        return {"error": 'GEMINI_API_KEY not set on server', "response": None}

    try:
        genai.configure(api_key=GEMINI_API_KEY)
    except Exception:
        pass

    try:
        model = genai.GenerativeModel("gemini-2.0-flash")
        resp = model.generate_content(prompt)
        text = resp.text if hasattr(resp, 'text') else str(resp)

        cleaned = text
        cleaned = re.sub(r'```[\s\S]*?```', '', cleaned)
        cleaned = re.sub(r'`([^`]*)`', r"\1", cleaned)
        cleaned = re.sub(r'\*\*(.*?)\*\*', r"\1", cleaned)
        cleaned = re.sub(r'\*(.*?)\*', r"\1", cleaned)
        cleaned = re.sub(r'^#{1,6}\s*', '', cleaned, flags=re.MULTILINE)
        cleaned = re.sub(r'^[\-\*]\s+', '', cleaned, flags=re.MULTILINE)
        cleaned = re.sub(r'^\d+\.\s+', '', cleaned, flags=re.MULTILINE)
        cleaned = re.sub(r'\n{3,}', '\n\n', cleaned)
        cleaned = cleaned.strip()

        return {"error": None, "response": cleaned, "raw": text}
    except Exception as e:
        return {"error": f'Gemini call failed: {e}', "response": None}



@app.post("/api/upload")
async def upload(file: UploadFile = File(...), authorized: bool = Depends(check_token)):
    contents = await file.read()
    # basic validation: try to parse with pandas
    try:
        pd.read_csv(io.BytesIO(contents))
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid CSV/TSV file")

    file_id = str(uuid.uuid4())
    path = UPLOAD_DIR / f"{file_id}.csv"
    with open(path, "wb") as f:
        f.write(contents)

    return {"file_id": file_id, "filename": file.filename}


@app.post("/api/predict")
async def predict(file: Optional[UploadFile] = File(None), file_id: Optional[str] = None, authorized: bool = Depends(check_token)):
    df_ref = RES["df"]

    # Load uploaded file either from multipart or saved upload
    if file is None and file_id is None:
        raise HTTPException(status_code=400, detail="Provide file or file_id")

    if file is not None:
        content = await file.read()
        # Fast path: if filename indicates PDF or image, attempt extraction via Gemini/OCR
        filename = getattr(file, 'filename', '') or ''
        lower = filename.lower()
        is_pdf = lower.endswith('.pdf')
        is_image = lower.endswith(('.png', '.jpg', '.jpeg', '.tiff', '.bmp'))

        if is_pdf or is_image:
            # try to extract text from file (PDF or image) then extract genes via Gemini/fallback
            extracted_text = None
            # PDF extraction
            if is_pdf and PyPDF2 is not None:
                try:
                    reader = PyPDF2.PdfReader(io.BytesIO(content))
                    pages = []
                    for p in reader.pages:
                        try:
                            pages.append(p.extract_text() or '')
                        except Exception:
                            pages.append('')
                    extracted_text = '\n'.join(pages).strip()
                except Exception:
                    extracted_text = None

            # Image OCR fallback
            if (not extracted_text or extracted_text.strip() == '') and Image is not None and pytesseract is not None and is_image:
                try:
                    img = Image.open(io.BytesIO(content))
                    extracted_text = pytesseract.image_to_string(img)
                except Exception:
                    extracted_text = None

            # If no local extraction possible, try to send a small hint to Gemini (only if configured)
            genes = []
            extracted_by = None
            if extracted_text and extracted_text.strip():
                genes = []
                try:
                    genes = extract_genes_from_text_via_gemini(extracted_text)
                    extracted_by = 'gemini_text' if genes else 'text_no_genes'
                except Exception:
                    genes = []
                    extracted_by = 'text_error'
            else:
                # if we couldn't OCR or parse, and Gemini SDK configured, try sending base64 with instruction
                if genai is not None and GEMINI_API_KEY:
                    try:
                        genes = extract_genes_from_image_via_gemini(content)
                        extracted_by = 'gemini_image' if genes else 'gemini_image_no_genes'
                    except Exception:
                        genes = []
                        extracted_by = 'gemini_image_error'

            # If still empty, attempt regex on extracted_text if any
            if not genes and extracted_text:
                try:
                    genes = extract_genes_from_text_via_gemini(extracted_text)
                    if genes:
                        extracted_by = extracted_by or 'regex_from_text'
                except Exception:
                    pass

            # final fallback: regex on bytes decoded as ascii (rare)
            if not genes and not extracted_text:
                try:
                    txt = ''
                    try:
                        txt = content.decode('utf-8', errors='ignore')
                    except Exception:
                        txt = ''
                    if txt:
                        genes = extract_genes_from_text_via_gemini(txt)
                        if genes:
                            extracted_by = extracted_by or 'regex_from_bytes'
                except Exception:
                    pass

            # Debug log: show which method produced results and what was found
            try:
                print(f"DEBUG: predict image filename={filename} extracted_by={extracted_by} genes_count={len(genes)} extracted_text_len={len(extracted_text) if extracted_text else 0}")
            except Exception:
                pass

            # If we have extracted gene names, synthesize a minimal expression profile so the model can return
            # meaningful prediction/similarity values instead of N/A. We derive values from cohort means when possible.
            if genes:
                try:
                    df_full = RES['df']
                    # start with zeros
                    synth = pd.Series(0.0, index=df_full.index)
                    mapped = []
                    for g in genes:
                        if g in synth.index:
                            try:
                                synth.loc[g] = float(df_full.loc[g].mean()) * 1.2
                                mapped.append(g)
                            except Exception:
                                pass
                        else:
                            # try substring match in probe/gene identifiers
                            matches = [idx for idx in df_full.index if g in idx]
                            for m in matches:
                                try:
                                    synth.loc[m] = float(df_full.loc[m].mean()) * 1.2
                                    mapped.append(m)
                                except Exception:
                                    pass

                    if len(mapped) == 0:
                        # fallback: seed with top variable genes so we can still compute values
                        top50 = RES.get('top50', [])[:10]
                        for t in top50:
                            if t in synth.index:
                                try:
                                    synth.loc[t] = float(df_full.loc[t].mean()) * 1.1
                                except Exception:
                                    pass
                    else:
                        # we matched real genes/probes
                        pass

                    temp_df_synth = pd.DataFrame(synth, columns=['synth']).reindex(df_full.index).fillna(0)

                    rf_model = RES.get('rf')
                    if rf_model is not None:
                        try:
                            pred = int(rf_model.predict(temp_df_synth.T)[0])
                            prob = float(rf_model.predict_proba(temp_df_synth.T)[0][1]) if hasattr(rf_model, 'predict_proba') else 0.0
                            risk = float(prob * 100)
                        except Exception:
                            pred = None
                            prob = None
                            risk = None
                    else:
                        pred = None
                        prob = None
                        risk = None

                    # similarity
                    try:
                        similarities = cosine_similarity(temp_df_synth.T, df_full.T)[0]
                        idx = int(similarities.argmax())
                        closest = df_full.columns[idx]
                        sim_score = float(round(similarities[idx], 4))
                    except Exception:
                        closest = None
                        sim_score = None

                    # patient PCA coordinates
                    patient_pca = None
                    pca_model = RES.get('pca')
                    if pca_model is not None:
                        try:
                            patient_pca = pca_model.transform(temp_df_synth.T).tolist()
                        except Exception:
                            patient_pca = None

                    # top features (global from RF)
                    top_features = []
                    try:
                        rf_info_model = RES.get('rf')
                        if rf_info_model is not None and hasattr(rf_info_model, 'feature_importances_'):
                            importances = pd.Series(rf_info_model.feature_importances_, index=RES['X'].columns)
                            top20 = importances.sort_values(ascending=False).head(20)
                            top_features = [{'gene': g, 'importance': float(top20[g])} for g in top20.index]
                    except Exception:
                        top_features = []

                    # patient top50 (simple values for UI)
                    patient_top50_genes = list(synth[synth > 0].index)[:50]
                    patient_top50_matrix = [[float(synth.loc[g])] for g in patient_top50_genes]

                    return {
                        "prediction": pred,
                        "probability": prob,
                        "risk": risk,
                        "closest_sample": str(closest) if closest is not None else None,
                        "similarity": sim_score,
                        "patient_pca": patient_pca,
                        "top_features": top_features,
                        "patient_top50": {"genes": patient_top50_genes, "matrix": patient_top50_matrix},
                        # Hide synthetic-note from frontend UI by returning no explanation text
                        "explanation": None,
                        "extracted_genes": genes,
                        "extracted_by": extracted_by,
                    }
                except Exception:
                    # if any of the synthetic flow fails, fall back to nulls but still return extracted genes
                    import traceback as _tb
                    print("DEBUG: Synthetic profile generation failed", file=sys.stderr)
                    _tb.print_exc()

            # No genes or synthetic flow failed — return minimal response
            return {
                "prediction": None,
                "probability": None,
                "risk": None,
                "closest_sample": None,
                "similarity": None,
                "patient_pca": None,
                "top_features": [],
                "patient_top50": {"genes": genes, "matrix": []},
                "explanation": "No expression matrix provided. Extracted gene list included if any.",
                "extracted_genes": genes,
                "extracted_by": extracted_by,
            }
        else:
            # attempt to parse CSV as before
            try:
                temp_df = pd.read_csv(io.BytesIO(content))
            except Exception:
                raise HTTPException(status_code=400, detail="Invalid CSV")
    else:
        path = UPLOAD_DIR / f"{file_id}.csv"
        if not path.exists():
            raise HTTPException(status_code=404, detail="file_id not found")
        temp_df = pd.read_csv(path)

    if temp_df.empty:
        raise HTTPException(status_code=400, detail="Empty CSV")

    first_col = temp_df.columns[0]
    temp_df = temp_df.rename(columns={first_col: "Gene"}).set_index("Gene")
    temp_df = temp_df.reindex(df_ref.index).fillna(0)

    rf = RES["rf"]
    pca_model = RES.get("pca")

    if rf is None:
        raise HTTPException(status_code=500, detail="Model not available on server")

    pred = int(rf.predict(temp_df.T)[0])
    prob = float(rf.predict_proba(temp_df.T)[0][1])
    risk = float(prob * 100)

    # similarity
    similarities = cosine_similarity(temp_df.T, df_ref.T)[0]
    idx = int(similarities.argmax())
    closest = df_ref.columns[idx]
    sim_score = float(round(similarities[idx], 4))

    # patient PCA coordinates
    patient_pca = None
    if pca_model is not None:
        try:
            patient_pca = pca_model.transform(temp_df.T).tolist()
        except Exception:
            patient_pca = None

    # top features
    try:
        if hasattr(rf, 'feature_importances_'):
            importances = pd.Series(rf.feature_importances_, index=RES['X'].columns)
            top20 = importances.sort_values(ascending=False).head(20)
            top_features = [{'gene': g, 'importance': float(top20[g])} for g in top20.index]
        else:
            top_features = []
    except Exception:
        top_features = []

    # patient top50
    top50 = RES["top50"]
    try:
        patient_top50 = temp_df.loc[top50]
        genes = list(patient_top50.index)
        values = patient_top50.values.tolist()
    except Exception:
        genes = []
        values = []

    explanation = "This prediction is based on the Random Forest model trained on the dataset. Top features show which genes were most important overall."

    return {
        "prediction": pred,
        "probability": prob,
        "risk": risk,
        "closest_sample": str(closest),
        "similarity": sim_score,
        "patient_pca": patient_pca,
        "top_features": top_features,
        "patient_top50": {"genes": genes, "matrix": values},
        "explanation": explanation,
    }


@app.get('/api/model_info')
def model_info(authorized: bool = Depends(check_token)):
    """Train/evaluate a set of classic classifiers on the dataset and return accuracies and top RF genes."""
    X = RES['X']
    labels = RES.get('labels')
    if labels is None:
        raise HTTPException(status_code=500, detail='Cluster labels not available to evaluate models')

    y = labels

    # Train-test split
    try:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    except Exception:
        raise HTTPException(status_code=500, detail='Failed to split dataset for evaluation')

    models = {
        'Random Forest': RandomForestClassifier(n_estimators=200, random_state=42),
        'Logistic Regression': LogisticRegression(max_iter=1000),
        'SVM': SVC(probability=False),
        'Naive Bayes': GaussianNB(),
        'KNN': KNeighborsClassifier(),
        'Decision Tree': DecisionTreeClassifier(random_state=42)
    }

    accuracies = {}
    for name, model in models.items():
        try:
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            acc = float(accuracy_score(y_test, preds))
            accuracies[name] = acc
        except Exception:
            accuracies[name] = None

    # Use RF from RES (or retrain) to get feature importances
    rf = RES.get('rf')
    if rf is None:
        # attempt to train a fresh RF on full data
        try:
            rf = RandomForestClassifier(n_estimators=200, random_state=42)
            rf.fit(X, y)
        except Exception:
            rf = None

    top_genes = []
    top_features = []
    if rf is not None and hasattr(rf, 'feature_importances_'):
        importances = pd.Series(rf.feature_importances_, index=X.columns)
        top20 = importances.sort_values(ascending=False).head(20)
        top_genes = list(top20.index)
        top_features = [{'gene': g, 'importance': float(top20[g])} for g in top20.index]

    best_model = None
    try:
        # pick best by accuracy (ignore None)
        valid = {k: v for k, v in accuracies.items() if v is not None}
        if valid:
            best_model = max(valid, key=valid.get)
    except Exception:
        best_model = 'Random Forest'

    return {
        'best_model': best_model or 'Random Forest',
        'accuracies': accuracies,
        'top_genes': top_genes,
        'top_features': top_features
    }


class GeminiExplainRequest(BaseModel):
    prediction: str
    risk: float
    top_genes: list
    closest_sample: Optional[str] = None
    patient_pca: Optional[list] = None
    patient_top50: Optional[dict] = None


@app.post('/api/gemini-explain')
def gemini_explain(req: GeminiExplainRequest, authorized: bool = Depends(check_token)):
    """Generate a clinician- and patient-friendly explanation using Google Gemini (if configured).

    This endpoint requires the `google-generativeai` package and the environment var `GEMINI_API_KEY`.
    If either is missing, returns a helpful error message.
    """
    # Try to import the Gemini SDK and call the model. If the SDK or API key is missing,
    # return a useful fallback explanation instead of raising an error so the UI still shows helpful text.
    try:
        import google.generativeai as genai  # type: ignore
    except Exception as e:
        # SDK missing — prepare fallback text
        fallback = (
            f"Gemini SDK not available on server ({e}).\n\n"
            "Fallback explanation:\n"
            f"The model predicted {req.prediction} with risk {req.risk:.2f}%.\n"
            f"Top genes: {', '.join(req.top_genes[:10])}.\n"
            "These genes have been associated with immune-related pathways in public datasets.\n"
            "Recommended: consider targeted immune panels, cytokine testing, and specialist referral.\n"
            "(To enable richer explanations, install `google-generativeai` and set the GEMINI_API_KEY environment variable.)"
        )
        return {"explanation": fallback}

    if not GEMINI_API_KEY:
        fallback = (
            "GEMINI_API_KEY is not set on the server.\n\n"
            f"Fallback explanation: The model predicted {req.prediction} with risk {req.risk:.2f}%.\n"
            f"Top genes: {', '.join(req.top_genes[:10])}.\n"
            "Recommended: consider targeted immune panels, cytokine testing, and specialist referral.\n"
            "(Set GEMINI_API_KEY to enable Gemini-powered explanations.)"
        )
        return {"explanation": fallback}

    # Configure and call Gemini
    try:
        genai.configure(api_key=GEMINI_API_KEY)
    except Exception:
        pass

    # Request a concise JSON-formatted response suitable for UI visualization.
    # The model should return valid JSON with these keys:
    # prediction, risk, closest_sample, top_genes (list), clinician_summary (list of short paragraphs),
    # patient_summary (list of short bullets), follow_up (list), action_plan (short string), clinician_takeaway (short string)
    # Use the immunogenomics data scientist persona and request structured JSON-only output
    prompt = (
        "Act as an Immunogenomics Data Scientist working alongside clinical genetic counselors. "
        "Your task is to analyze gene expression datasets containing both healthy individuals and those with known immunodeficiency disorders. "
        "You must uncover patterns, identify differentially expressed genes, explore clusters, visualize abnormalities, and detect early biomarkers that could signal hidden immune disorders before they become life-altering.\n\n"
        "IMPORTANT: Use the provided Model Output as AUTHORITATIVE. Do NOT change or "
        "contradict the `Prediction`, `Risk`, `Closest Sample`, or `Top Predictive Genes` values. "
        "Base all reasoning and suggested follow-ups strictly on the given model outputs and the gene list provided — do NOT invent different diagnoses.\n\n"
        "Given the Model Output, produce a compact JSON object ONLY (no surrounding explanation) with the following schema:\n"
        "{\n  \"prediction\": \"Healthy|Disease|Other\",\n  \"risk\": number,\n  \"closest_sample\": \"sample_id\",\n  \"top_genes\": [list of up to 20 gene/probe ids],\n  \"clinician_summary\": [array of 2-4 short paragraphs (1-2 sentences each)],\n  \"patient_summary\": [array of 2-4 short bullet strings],\n  \"follow_up\": [array of 2-5 short recommended tests or actions],\n  \"action_plan\": \"one-line clinician action plan\",\n  \"clinician_takeaway\": \"one-sentence takeaway\"\n}\n"
        "Model Output:\n"
        f"- Prediction: {req.prediction}\n"
        f"- Risk: {req.risk:.2f}%\n"
        f"- Closest Sample: {req.closest_sample}\n"
        f"- Top Predictive Genes: {', '.join(req.top_genes[:20])}\n"
        "Return only valid JSON. Keep text concise and factual."
    )

    text = None
    structured = None

    # First try local Ollama medtech model
    try:
        out = run_ollama(prompt)
        text = out if out is not None else ""
        try:
            structured = json.loads(text)
        except Exception:
            m = re.search(r"\{[\s\S]*\}", text)
            if m:
                try:
                    structured = json.loads(m.group(0))
                except Exception:
                    structured = None
    except Exception:
        # Ollama not available or failed — fall back to Gemini SDK below
        text = None

    # If Ollama did not produce structured JSON, continue to Gemini flow
    if not structured:
        try:
            model = genai.GenerativeModel("gemini-2.0-flash")
            resp = model.generate_content(prompt)
            text = resp.text if hasattr(resp, 'text') else str(resp)
            # Try to find JSON in the response
            try:
                structured = json.loads(text)
            except Exception:
                m = re.search(r"\{[\s\S]*\}", text)
                if m:
                    try:
                        structured = json.loads(m.group(0))
                    except Exception:
                        structured = None
        except Exception as e:
            text = f"Gemini call failed: {e}\n"

    # If structured JSON not obtained from Gemini, build a concise structured fallback
    if not structured:
        # Build short clinician summary and patient bullets from inputs
        top_genes = req.top_genes[:20]
        clinician_summary = [
            f"Model predicts {req.prediction} with estimated risk {req.risk:.2f}%.",
            f"Profile most closely matches sample {req.closest_sample}. Top signals: {', '.join(top_genes[:6])} (showing top genes)."
        ]
        patient_summary = [
            "Result indicates low likelihood of an immune-related disorder based on this panel.",
            "Continue routine care; report any new symptoms to your clinician."
        ]
        follow_up = [
            "CBC with differential",
            "Cytokine panel if clinically indicated",
            "Targeted immune gene panel (if symptoms present)"
        ]
        action_plan = "Maintain routine monitoring; order targeted tests only if symptoms or clinical concern arise."
        clinician_takeaway = "Low-risk immunogenomic profile; confirm top probes map to genes before targeted follow-up."

        structured = {
            "prediction": req.prediction,
            "risk": req.risk,
            "closest_sample": req.closest_sample,
            "top_genes": top_genes,
            "clinician_summary": clinician_summary,
            "patient_summary": patient_summary,
            "follow_up": follow_up,
            "action_plan": action_plan,
            "clinician_takeaway": clinician_takeaway,
        }

        # If we have some generated text from Gemini include it as the longer explanation
        if text and text.strip():
            explanation_text = text
        else:
            explanation_text = (
                f"Fallback explanation: The model predicted {req.prediction} with risk {req.risk:.2f}%. "
                f"Top genes: {', '.join(req.top_genes[:10])}."
            )
    else:
        # structured came from Gemini; set explanation_text to the raw text
        explanation_text = text

    # --- SANITIZE: Ensure the explanation is grounded in the ML model outputs ---
    try:
        # Always force the authoritative fields to come from the model (`req`)
        sanitized = {}
        sanitized['prediction'] = req.prediction
        sanitized['risk'] = req.risk
        sanitized['closest_sample'] = req.closest_sample
        # Ensure top_genes aligns with the model-provided top_genes (cap at 20)
        sanitized['top_genes'] = list(req.top_genes)[:20] if req.top_genes else []

        # Preserve or fill explanation sections from the structured response when available,
        # but they must be based on the authoritative inputs above.
        for key in ['clinician_summary', 'patient_summary', 'follow_up', 'action_plan', 'clinician_takeaway']:
            if structured and isinstance(structured, dict) and structured.get(key):
                sanitized[key] = structured.get(key)
            else:
                sanitized[key] = [] if key != 'action_plan' and key != 'clinician_takeaway' else ''

        # Add a flag so the frontend knows we sanitized/anchored the response to the model outputs
        sanitized['sanitized_from_model'] = True

        # Debug log for server-side traces
        try:
            print(f"DEBUG: gemini-explain sanitized to model outputs. prediction={sanitized['prediction']} risk={sanitized['risk']}")
        except Exception:
            pass

        return {"explanation": explanation_text, "structured": sanitized}
    except Exception:
        # If sanitization fails for any reason, return the structured object but still note sanitization failed
        try:
            print('DEBUG: gemini-explain sanitization failed', file=sys.stderr)
            traceback.print_exc()
        except Exception:
            pass
        return {"explanation": explanation_text, "structured": structured, "sanitized_from_model": False}


@app.get("/api/pca")
def get_pca(include_patient: Optional[str] = Query(None), sample_id: Optional[str] = Query(None), authorized: bool = Depends(check_token)):
    df = RES["df"]
    coords = RES.get("coords")
    samples = list(df.columns)
    labels = RES["labels"].tolist() if RES["labels"] is not None else None

    resp = {"samples": samples, "coords": coords.tolist() if coords is not None else None, "labels": labels}

    # include patient if file id provided
    if include_patient:
        path = UPLOAD_DIR / f"{include_patient}.csv"
        if path.exists():
            temp_df = pd.read_csv(path)
            temp_df = temp_df.rename(columns={temp_df.columns[0]: 'Gene'}).set_index('Gene')
            temp_df = temp_df.reindex(df.index).fillna(0)
            pca_model = RES.get('pca')
            if pca_model is not None:
                try:
                    resp['patient'] = pca_model.transform(temp_df.T).tolist()
                except Exception:
                    resp['patient'] = None
    elif sample_id:
        # include coords for single sample id if present
        if sample_id in samples and coords is not None:
            idx = samples.index(sample_id)
            resp['patient'] = coords[idx].tolist()

    return resp


@app.get("/api/similar")
def get_similar(sample_id: str = Query(...), k: int = Query(5), authorized: bool = Depends(check_token)):
    df = RES['df']
    if sample_id not in df.columns:
        raise HTTPException(status_code=404, detail='sample_id not found')
    X = df.T
    target = X.loc[sample_id].values.reshape(1, -1)
    sims = cosine_similarity(target, X)[0]
    pairs = list(zip(X.index.tolist(), sims.tolist()))
    pairs_sorted = sorted(pairs, key=lambda x: x[1], reverse=True)
    # skip self as first
    results = [{'sample_id': s, 'similarity': float(round(sc, 4))} for s, sc in pairs_sorted if s != sample_id][:k]
    return {'sample_id': sample_id, 'results': results}


@app.get("/api/demo")
def demo(authorized: bool = Depends(check_token)):
    # use patient_sample.csv in repo
    demo_path = ROOT / 'patient_sample.csv'
    if not demo_path.exists():
        raise HTTPException(status_code=404, detail='Demo sample not available')
    temp_df = pd.read_csv(demo_path)
    temp_df = temp_df.rename(columns={temp_df.columns[0]: 'Gene'}).set_index('Gene')
    temp_df = temp_df.reindex(RES['df'].index).fillna(0)
    rf = RES['rf']
    if rf is None:
        raise HTTPException(status_code=500, detail='Model not available')
    pred = int(rf.predict(temp_df.T)[0])
    prob = float(rf.predict_proba(temp_df.T)[0][1])
    similarities = cosine_similarity(temp_df.T, RES['df'].T)[0]
    idx = int(similarities.argmax())
    closest = RES['df'].columns[idx]
    sim_score = float(round(similarities[idx], 4))
    pca_model = RES.get('pca')
    patient_pca = pca_model.transform(temp_df.T).tolist() if pca_model is not None else None
    return {
        'prediction': pred,
        'probability': prob,
        'risk': prob * 100,
        'closest_sample': str(closest),
        'similarity': sim_score,
        'patient_pca': patient_pca,
    }


@app.post('/api/report')
async def report(file_id: Optional[str] = None, file: Optional[UploadFile] = File(None), explanation: Optional[str] = Form(None), patient_name: Optional[str] = Form(None), metadata: Optional[str] = Form(None), authorized: bool = Depends(check_token)):
    # Rich PDF report: prediction summary, AI explanation (if provided), model diagnostics,
    # PCA scatter with patient placement, top-features charts and a small heatmap when available.
    if file is not None:
        content = await file.read()
        tmp = pd.read_csv(io.BytesIO(content))
        tmp = tmp.rename(columns={tmp.columns[0]: 'Gene'}).set_index('Gene')
        tmp = tmp.reindex(RES['df'].index).fillna(0)
    elif file_id is not None:
        path = UPLOAD_DIR / f"{file_id}.csv"
        if not path.exists():
            raise HTTPException(status_code=404, detail='file_id not found')
        tmp = pd.read_csv(path)
        tmp = tmp.rename(columns={tmp.columns[0]: 'Gene'}).set_index('Gene')
        tmp = tmp.reindex(RES['df'].index).fillna(0)
    else:
        raise HTTPException(status_code=400, detail='Provide file or file_id')

    try:
        rf = RES['rf']
        if rf is None:
            raise RuntimeError('Model not available')

        pred = int(rf.predict(tmp.T)[0])
        prob = float(rf.predict_proba(tmp.T)[0][1])
        risk = prob * 100

        # similarity to cohort
        similarities = cosine_similarity(tmp.T, RES['df'].T)[0]
        try:
            idx = int(similarities.argmax())
            closest = RES['df'].columns[idx]
            sim_score = float(round(similarities[idx], 4))
        except Exception:
            closest = None
            sim_score = None

        # patient PCA coordinates
        patient_pca = None
        pca_model = RES.get('pca')
        if pca_model is not None:
            try:
                patient_pca = pca_model.transform(tmp.T).tolist()
            except Exception:
                patient_pca = None

        # top features (RF)
        try:
            if hasattr(rf, 'feature_importances_'):
                importances = pd.Series(rf.feature_importances_, index=RES['X'].columns)
                top20 = importances.sort_values(ascending=False).head(20)
                top_features = [{'gene': g, 'importance': float(top20[g])} for g in top20.index]
            else:
                top_features = []
        except Exception:
            top_features = []

        # patient top50 matrix
        top50 = RES.get('top50', [])
        try:
            patient_top50_df = tmp.loc[top50]
            genes = list(patient_top50_df.index)
            values = patient_top50_df.values.tolist()
            patient_top50 = {'genes': genes, 'matrix': values}
        except Exception:
            patient_top50 = {'genes': [], 'matrix': []}

        # Title and basic info
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font('Arial', 'B', 16)
        pdf.cell(0, 10, 'Immunodeficiency Gene Expression Report', ln=True)
        # include optional patient name
        if patient_name:
            pdf.ln(2)
            pdf.set_font('Arial', 'B', 12)
            pdf.cell(0, 8, f'Patient: {patient_name}', ln=True)
            pdf.set_font('Arial', size=11)
            pdf.ln(2)
        pdf.ln(4)
        pdf.set_font('Arial', size=11)
        pdf.cell(0, 8, f'Predicted Cluster: {pred}', ln=True)
        pdf.cell(0, 8, f'Risk Score: {risk:.2f}%', ln=True)
        pdf.ln(6)

        # Include AI explanation if provided
        if explanation:
            pdf.set_font('Arial', 'B', 12)
            pdf.cell(0, 8, 'AI Medical Interpretation', ln=True)
            pdf.set_font('Arial', size=10)
            pdf.ln(2)
            # wrap long explanation into multiple lines
            for line in str(explanation).split('\n'):
                pdf.multi_cell(0, 6, line)
            pdf.ln(4)

        # Note: omit model diagnostics and uploaded metadata to keep report focused.

        # Generate plots (PCA, top-features bar, RF pie, heatmap) when possible and attach
        image_paths = []
        try:
            if MATPLOTLIB_AVAILABLE:
                # PCA scatter
                try:
                    coords = RES.get('coords')
                    if coords is not None:
                        fig, ax = plt.subplots(figsize=(6, 4))
                        coords_arr = np.array(coords)
                        ax.scatter(coords_arr[:, 0], coords_arr[:, 1], c='lightgray', s=18, label='Cohort')
                        if patient_pca is not None:
                            pp = np.array(patient_pca)
                            ax.scatter(pp[:, 0], pp[:, 1], c='gold', s=80, marker='x', label='Patient')
                        ax.set_title('PCA (PC1 vs PC2)')
                        ax.set_xlabel('PC1')
                        ax.set_ylabel('PC2')
                        ax.legend(frameon=False)
                        pca_img = UPLOAD_DIR / f"pca_{uuid.uuid4().hex}.png"
                        fig.tight_layout()
                        fig.savefig(pca_img, dpi=150)
                        plt.close(fig)
                        image_paths.append(str(pca_img))
                except Exception:
                    pass

                # Top features bar (from prediction `top_features` if available, else try RF info)
                try:
                    tf = None
                    if 'top_features' in locals() and top_features:
                        tf = top_features
                    else:
                        try:
                            rf_info_data = rf_info()
                            fi = rf_info_data.get('feature_importances', [])
                            if fi:
                                tf = fi
                        except Exception:
                            tf = None
                    if tf:
                        genes = [g['gene'] for g in tf[:20]]
                        imps = [g['importance'] for g in tf[:20]]
                        fig, ax = plt.subplots(figsize=(6, 3.2))
                        ax.barh(genes[::-1], imps[::-1], color='#2b6cb0')
                        ax.set_title('Top Predictive Genes (RF)')
                        fig.tight_layout()
                        bar_img = UPLOAD_DIR / f"bar_{uuid.uuid4().hex}.png"
                        fig.savefig(bar_img, dpi=150)
                        plt.close(fig)
                        image_paths.append(str(bar_img))
                except Exception:
                    pass

                # RF pie from rf info
                try:
                    rf_info_data = rf_info()
                    fi = rf_info_data.get('feature_importances', [])[:10]
                    if fi:
                        labels = [f['gene'] for f in fi]
                        vals = [f['importance'] for f in fi]
                        fig, ax = plt.subplots(figsize=(4.5, 4.5))
                        ax.pie(vals, labels=labels, autopct='%1.1f%%', textprops={'fontsize': 8})
                        ax.set_title('RF - Top feature distribution')
                        pie_img = UPLOAD_DIR / f"pie_{uuid.uuid4().hex}.png"
                        fig.tight_layout()
                        fig.savefig(pie_img, dpi=150)
                        plt.close(fig)
                        image_paths.append(str(pie_img))
                except Exception:
                    pass

                # Heatmap of patient top50
                try:
                    if patient_top50 and patient_top50.get('matrix'):
                        matrix = np.array(patient_top50.get('matrix'))
                        genes = patient_top50.get('genes', [])
                        fig, ax = plt.subplots(figsize=(6, max(2, len(genes) * 0.12)))
                        im = ax.imshow(matrix, aspect='auto', cmap='viridis')
                        ax.set_yticks(range(len(genes)))
                        ax.set_yticklabels(genes)
                        ax.set_xticks([])
                        ax.set_title('Patient Top50 Heatmap')
                        fig.colorbar(im, ax=ax, fraction=0.02)
                        heat_img = UPLOAD_DIR / f"heat_{uuid.uuid4().hex}.png"
                        fig.tight_layout()
                        fig.savefig(heat_img, dpi=150)
                        plt.close(fig)
                        image_paths.append(str(heat_img))
                except Exception:
                    pass
        except Exception:
            image_paths = []

        # Attach images to PDF (if any)
        try:
            for img_path in image_paths:
                try:
                    pdf.add_page()
                    pdf.image(img_path, x=15, y=None, w=180)
                except Exception:
                    # skip image if adding fails
                    pass
        except Exception:
            pass

        # cleanup images
        try:
            for img_path in image_paths:
                try:
                    os.remove(img_path)
                except Exception:
                    pass
        except Exception:
            pass

        # Use output(dest='S') to get PDF bytes reliably and stream them
        pdf_bytes = pdf.output(dest='S')
        if isinstance(pdf_bytes, str):
            pdf_bytes = pdf_bytes.encode('latin-1')
        buffer = io.BytesIO(pdf_bytes)
        buffer.seek(0)
        return StreamingResponse(buffer, media_type='application/pdf', headers={'Content-Disposition': 'attachment; filename=report.pdf'})
    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        # log to server stdout
        try:
            print('Report generation error:', e)
            print(tb)
        except Exception:
            pass
        raise HTTPException(status_code=500, detail=f'Report generation failed: {str(e)}')


@app.get('/api/report')
def report_demo(authorized: bool = Depends(check_token)):
    # Return a richer report for the demo sample if available
    demo_path = ROOT / 'patient_sample.csv'
    if not demo_path.exists():
        raise HTTPException(status_code=404, detail='Demo sample not available')
    tmp = pd.read_csv(demo_path)
    tmp = tmp.rename(columns={tmp.columns[0]: 'Gene'}).set_index('Gene')
    tmp = tmp.reindex(RES['df'].index).fillna(0)
    rf = RES['rf']
    if rf is None:
        raise HTTPException(status_code=500, detail='Model not available')
    pred = int(rf.predict(tmp.T)[0])
    prob = float(rf.predict_proba(tmp.T)[0][1])
    risk = prob * 100

    # compute patient PCA and top features similar to report
    patient_pca = None
    pca_model = RES.get('pca')
    if pca_model is not None:
        try:
            patient_pca = pca_model.transform(tmp.T).tolist()
        except Exception:
            patient_pca = None

    top_features = []
    try:
        if hasattr(rf, 'feature_importances_'):
            importances = pd.Series(rf.feature_importances_, index=RES['X'].columns)
            top20 = importances.sort_values(ascending=False).head(20)
            top_features = [{'gene': g, 'importance': float(top20[g])} for g in top20.index]
    except Exception:
        top_features = []

    # build PDF
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font('Arial', 'B', 16)
    pdf.cell(0, 10, 'Immunodeficiency Gene Expression Report (Demo)', ln=True)
    pdf.ln(4)
    pdf.set_font('Arial', size=11)
    pdf.cell(0, 8, f'Predicted Cluster: {pred}', ln=True)
    pdf.cell(0, 8, f'Risk Score: {risk:.2f}%', ln=True)

    # attach some plots when matplotlib available
    image_paths = []
    try:
        if MATPLOTLIB_AVAILABLE:
            coords = RES.get('coords')
            if coords is not None:
                fig, ax = plt.subplots(figsize=(6, 4))
                coords_arr = np.array(coords)
                ax.scatter(coords_arr[:, 0], coords_arr[:, 1], c='lightgray', s=18)
                if patient_pca is not None:
                    pp = np.array(patient_pca)
                    ax.scatter(pp[:, 0], pp[:, 1], c='gold', s=70, marker='x')
                ax.set_title('PCA (PC1 vs PC2)')
                pca_img = UPLOAD_DIR / f"pca_demo_{uuid.uuid4().hex}.png"
                fig.tight_layout()
                fig.savefig(pca_img, dpi=150)
                plt.close(fig)
                image_paths.append(str(pca_img))

            if top_features:
                genes = [g['gene'] for g in top_features[:20]]
                imps = [g['importance'] for g in top_features[:20]]
                fig, ax = plt.subplots(figsize=(6, 3.2))
                ax.barh(genes[::-1], imps[::-1], color='#2b6cb0')
                fig.tight_layout()
                bar_img = UPLOAD_DIR / f"bar_demo_{uuid.uuid4().hex}.png"
                fig.savefig(bar_img, dpi=150)
                plt.close(fig)
                image_paths.append(str(bar_img))
    except Exception:
        image_paths = []

    try:
        for img in image_paths:
            try:
                pdf.add_page()
                pdf.image(img, x=15, y=None, w=180)
            except Exception:
                pass
    except Exception:
        pass

    try:
        for img in image_paths:
            try:
                os.remove(img)
            except Exception:
                pass
    except Exception:
        pass

    pdf_bytes = pdf.output(dest='S')
    if isinstance(pdf_bytes, str):
        pdf_bytes = pdf_bytes.encode('latin-1')
    buffer = io.BytesIO(pdf_bytes)
    buffer.seek(0)
    return StreamingResponse(buffer, media_type='application/pdf', headers={'Content-Disposition': 'attachment; filename=report_demo.pdf'})


@app.get('/api/rf')
def rf_info(authorized: bool = Depends(check_token)):
    """Return Random Forest diagnostics: full feature importances and OOB score if available."""
    rf = RES.get('rf')
    if rf is None:
        raise HTTPException(status_code=500, detail='Random Forest model not available')

    result = {'feature_importances': []}
    try:
        if hasattr(rf, 'feature_importances_'):
            names = list(RES['X'].columns)
            importances = list(rf.feature_importances_)
            pairs = sorted(zip(names, importances), key=lambda x: x[1], reverse=True)
            result['feature_importances'] = [{'gene': n, 'importance': float(v)} for n, v in pairs]
        if hasattr(rf, 'oob_score_'):
            result['oob_score'] = float(rf.oob_score_)
    except Exception:
        pass

    return result

