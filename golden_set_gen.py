import os
import sys
import re
import json
import uuid
import random
import time
import argparse
import pandas as pd
import tiktoken
from tqdm import tqdm
from langchain_text_splitters import RecursiveCharacterTextSplitter
from groq import Groq, RateLimitError
from dotenv import load_dotenv

# Ensure UTF-8 output encoding on Windows console
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

load_dotenv()
api_key = os.getenv("GROQ_API_KEY")


# =====================================================================
# 1. ADVANCED LLM CLIENT WITH RATE-LIMIT BALANCING
# =====================================================================
class GoldenSetLLMClient:
    """Handles connections with robust Exponential Backoff and rate-limit guardrails."""

    def __init__(self, provider="groq", model_name="openai/gpt-oss-120b", api_key=None, base_url=None):
        self.provider = provider.lower()
        self.api_key = api_key or os.getenv("GROQ_API_KEY")

        # Model normalization: map unsupported or placeholder models to fast, reliable Groq models
        raw_name = (model_name or "llama-3.1-8b-instant").strip()
        if raw_name.startswith("groq/"):
            raw_name = raw_name[len("groq/"):]

        if "gpt-oss" in raw_name.lower() or "qwen" in raw_name.lower():
            print(f"ℹ️ [Model Normalization] '{raw_name}' is not directly hosted on Groq free tier. Using 'llama-3.1-8b-instant'.")
            self.model_name = "openai/gpt-oss-120b"
        else:
            self.model_name = raw_name

        if self.provider == "groq":
            if not self.api_key:
                raise ValueError("GROQ_API_KEY is not set in environment or .env file.")
            self.client = Groq(
                base_url=base_url,
                api_key=self.api_key
            )
        else:
            raise ValueError(f"Provider '{provider}' not valid. Choose 'groq'.")

    def generate_qa_pair(self, system_prompt, user_prompt, max_retries=7):
        """Sends tasks to the engine, smoothly handling rate limits (429) via parsed wait times and backoff."""
        base_delay = 5.0  # Safe initial sleep time in seconds if throttled

        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    temperature=0.15,
                    response_format={"type": "json_object"}
                )
                raw_content = response.choices[0].message.content or "{}"
                # Clean markdown fences if the LLM wrapped the JSON
                raw_content = raw_content.strip()
                if raw_content.startswith("```json"):
                    raw_content = raw_content[7:]
                elif raw_content.startswith("```"):
                    raw_content = raw_content[3:]
                if raw_content.endswith("```"):
                    raw_content = raw_content[:-3]

                return json.loads(raw_content.strip())

            except RateLimitError as e:
                sleep_duration = None

                # 1. Inspect response headers for retry-after hints
                if hasattr(e, 'response') and e.response is not None:
                    headers = getattr(e.response, "headers", {})
                    for hdr in ["retry-after", "retry-after-ms", "x-ratelimit-reset-requests", "x-ratelimit-reset-tokens"]:
                        val = headers.get(hdr)
                        if val:
                            try:
                                if hdr == "retry-after-ms":
                                    sleep_duration = (float(val) / 1000.0) + 1.0
                                else:
                                    sleep_duration = float(val) + 1.0
                                break
                            except (ValueError, TypeError):
                                pass

                # 2. Parse exact cooldown from Groq error message (e.g. "Please try again in 14.3s")
                if sleep_duration is None:
                    match = re.search(r"try again in ([\d\.]+)s", str(e), re.I)
                    if match:
                        try:
                            sleep_duration = float(match.group(1)) + 1.0
                        except ValueError:
                            pass

                # 3. Fallback exponential backoff with jitter
                if sleep_duration is None:
                    jitter = random.uniform(0.5, 1.5)
                    sleep_duration = max(6.0, base_delay * (1.8 ** attempt)) + jitter

                print(f"\n⚠️ [429 Throttled] Backing off for {sleep_duration:.2f}s (Attempt {attempt + 1}/{max_retries})...")
                time.sleep(sleep_duration)

            except Exception as e:
                print(f"\n❌ [Engine Error] Generation failed unexpectedly: {e}")
                return None

        print(f"\n🛑 [Engine Failure] Max retries ({max_retries}) exhausted.")
        return None


# =====================================================================
# 2. EXPERT FINANCIAL DISCIPLINE SYSTEM INSTRUCTIONS
# =====================================================================
FINANCIAL_GOLDEN_PROMPT = """
You are a senior institutional equity research analyst evaluating S&P 500 corporate earnings transcripts.
Your task is to synthesize one highly rigorous, complex Question and Answer (QA) pair based on the provided text chunk.

You must output a valid JSON object matching this exact format:
{
  "question": "A sharp, buy-side analyst style question targeting financial realities.",
  "ground_truth": "The complete, mathematically accurate answer extracted directly from the text."
}

STRICT INSTRUCTIONS:
1. No Self-References: Never use terms like 'the text', 'the transcript', 'this quarter', or 'the document' in the question. Construct it as a real-world query.
2. Focus Areas: Explicitly target quantitative variables: Revenue, Basis points (bps), Gross/Operating/Net margins, GAAP vs Non-GAAP adjustments, CapEx guidance, segment metrics, or localized macroeconomic headwinds.
3. Verification: Ensure the question CANNOT be answered without reading this exact chunk.
4. Filtering: If the text chunk contains only operator boilerplate instructions, participant introductions, or legal safe-harbor warnings, return exactly: {"question": "SKIP", "ground_truth": "SKIP"}
"""


# =====================================================================
# 3. TOKEN-AWARE CHUNKING ENGINE FOR FINANCIAL DATA
# =====================================================================
def chunk_financial_transcript(text, chunk_size=700, chunk_overlap=120):
    """Splits transcripts by token metrics to protect financial tables and fit comfortably under TPM limits."""
    tokenizer = tiktoken.get_encoding("cl100k_base")

    def get_token_length(text_input):
        return len(tokenizer.encode(text_input))

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=get_token_length,
        separators=["\n\n", "\n", ". ", "? ", "! ", " "]
    )
    return splitter.split_text(text)


def extract_text_from_row(row, text_column="structured_content"):
    """Safely extracts transcript text whether stored as plain string or numpy ndarray of speaker dicts."""
    val = row.get(text_column)
    if val is None or (isinstance(val, float) and pd.isna(val)):
        val = row.get("content", "")

    # Check if structured_content is an array/list of speaker dicts
    if isinstance(val, (list, tuple)) or (hasattr(val, "__iter__") and not isinstance(val, (str, bytes, dict))):
        parts = []
        for item in val:
            if isinstance(item, dict):
                spk = item.get("speaker") or item.get("speaker_name") or ""
                txt = item.get("text") or item.get("content") or ""
                if spk and txt:
                    parts.append(f"{spk}: {txt}")
                elif txt:
                    parts.append(txt)
            elif isinstance(item, str):
                parts.append(item)
        if parts:
            return "\n\n".join(parts)

    return str(val) if val is not None else ""


def save_dataset_artifacts(records, base_path):
    """Saves dataset in Parquet, JSONL, JSON, and CSV formats."""
    if not records:
        return
    df = pd.DataFrame(records)
    parquet_path = f"{base_path}.parquet"
    jsonl_path = f"{base_path}.jsonl"
    json_path = f"{base_path}.json"
    csv_path = f"{base_path}.csv"

    # 1. Parquet
    df.to_parquet(parquet_path, index=False)
    # 2. JSONL
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    # 3. JSON (compatible with evaluate_rag.py --dataset)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)
    # 4. CSV (flattening metadata & contexts for easy inspection)
    flat_records = []
    for r in records:
        flat_records.append({
            "eval_id": r.get("eval_id"),
            "symbol": r.get("symbol"),
            "year": r.get("year"),
            "quarter": r.get("quarter"),
            "question": r.get("question"),
            "ground_truth": r.get("ground_truth"),
            "contexts": " | ".join(r.get("contexts", [])),
        })
    pd.DataFrame(flat_records).to_csv(csv_path, index=False)


# =====================================================================
# 4. SEQUENTIAL TICKER-BY-TICKER GENERATION PIPELINE
# =====================================================================
def execute_golden_set_generation(
        input_parquet_path="data/raw/transcripts.parquet",
        output_base_path="eval_output/golden_dataset",
        text_column="structured_content",
        metadata_columns=["symbol", "year", "quarter"],
        target_tickers=None,
        target_sample_size=30,
        provider="groq",
        model_name="llama-3.1-8b-instant",  # 8B provides high rate limits (30 RPM, 30k+ TPM)
        api_key=None,
        base_url=None,
        cooldown_period=3.5  # Pauses between requests to respect Groq free-tier limits
):
    if target_tickers is None:
        # Strictly sequential order requested: DELL first, then MSFT, then ODFL
        target_tickers = ["DELL", "MSFT", "ODFL"]

    print(f"🔄 Stage 1: Ingesting source Parquet collection from {input_parquet_path}...")
    df = pd.read_parquet(input_parquet_path)

    # 1. Normalize Symbol Column
    sym_col = "symbol" if "symbol" in df.columns else "ticker"
    if sym_col not in df.columns:
        raise KeyError("Neither 'symbol' nor 'ticker' column was found in the source dataset.")

    df["symbol"] = df[sym_col].astype(str).str.upper()
    df = df[df["symbol"].isin(target_tickers)]
    print(f"🎯 Filtered dataset to target tickers {target_tickers}. Found {len(df)} matching rows.")

    if df.empty:
        print("⚠️ Warning: No rows matched your target tickers. Execution halted.")
        return pd.DataFrame()

    # 2. Strict Quota Allocation per Ticker
    base_quota = target_sample_size // len(target_tickers)
    remainder = target_sample_size % len(target_tickers)

    ticker_quotas = {ticker: base_quota for ticker in target_tickers}
    for i in range(remainder):
        ticker_quotas[target_tickers[i]] += 1

    print(f"📊 Target Quotas Calculated: {ticker_quotas}")

    llm_engine = GoldenSetLLMClient(
        provider=provider,
        model_name=model_name,
        api_key=api_key,
        base_url=base_url
    )

    golden_dataset = []
    ticker_counts = {ticker: 0 for ticker in target_tickers}
    overall_progress = tqdm(total=target_sample_size, desc="Overall Golden Set Progress")

    # 3. Process Tickers Sequentially: DELL -> MSFT -> ODFL
    for ticker_idx, ticker in enumerate(target_tickers, start=1):
        quota = ticker_quotas[ticker]
        print(f"\n{'=' * 65}")
        print(f"🏢 Step {ticker_idx}/{len(target_tickers)}: Generating Golden Set for {ticker} (Quota: {quota} Q&As)")
        print(f"{'=' * 65}")

        ticker_df = df[df["symbol"] == ticker].copy()
        if ticker_df.empty:
            print(f"⚠️ No rows found for ticker {ticker}. Skipping.")
            continue

        # Sort by year and quarter descending to prioritize recent corporate transcripts
        sort_cols = [c for c in ["year", "fiscal_year", "quarter"] if c in ticker_df.columns]
        if sort_cols:
            ticker_df = ticker_df.sort_values(by=sort_cols, ascending=False)

        # Gather and chunk transcripts for this specific ticker
        candidate_chunks = []
        for _, row in ticker_df.iterrows():
            yr = str(row.get("year", row.get("fiscal_year", "Unknown")))
            qtr = str(row.get("quarter", "Unknown"))
            meta_payload = {
                "symbol": ticker,
                "ticker": ticker,
                "year": yr,
                "fiscal_year": yr,
                "quarter": qtr,
            }
            for col in metadata_columns:
                if col in row and col not in meta_payload:
                    meta_payload[col] = str(row[col])

            raw_text = extract_text_from_row(row, text_column=text_column)
            if not raw_text or len(raw_text.strip()) < 200:
                continue

            chunks = chunk_financial_transcript(raw_text)
            for chunk in chunks:
                if len(chunk.strip()) > 150:
                    candidate_chunks.append({
                        "ticker": ticker,
                        "year": yr,
                        "quarter": qtr,
                        "chunk": chunk,
                        "meta_payload": meta_payload
                    })

        print(f"📦 Collected {len(candidate_chunks)} candidate chunks for {ticker} across {len(ticker_df)} transcripts.")

        # Deterministically shuffle this ticker's chunks to sample across the transcripts
        rng = random.Random(42 + ticker_idx * 100)
        rng.shuffle(candidate_chunks)

        ticker_bar = tqdm(total=quota, desc=f"Curating {ticker} Q&As", leave=True)

        for item in candidate_chunks:
            if ticker_counts[ticker] >= quota:
                break

            chunk = item["chunk"]
            meta_payload = item["meta_payload"]
            yr = item["year"]
            qtr = item["quarter"]

            user_payload = f"""
Context Framework Details:
Ticker: {ticker} | FY: {yr} | Q: {qtr}

Source Transcript Text:
--------------------------------------------------
{chunk}
--------------------------------------------------
"""

            qa_output = llm_engine.generate_qa_pair(FINANCIAL_GOLDEN_PROMPT, user_payload)

            # Respect rate limits with cooldown pause after each API call
            time.sleep(cooldown_period)

            if not qa_output:
                # If an error exhausted retries, add extra safety delay before trying next chunk
                time.sleep(5.0)
                continue

            q_text = str(qa_output.get("question", "")).strip()
            gt_text = str(qa_output.get("ground_truth", "")).strip()

            if not q_text or not gt_text or q_text.upper() == "SKIP" or gt_text.upper() == "SKIP":
                continue

            golden_record = {
                "eval_id": str(uuid.uuid4()),
                "symbol": ticker,
                "year": yr,
                "quarter": qtr,
                "question": q_text,
                "contexts": [chunk],
                "ground_truth": gt_text,
                "metadata": meta_payload
            }

            golden_dataset.append(golden_record)
            ticker_counts[ticker] += 1
            ticker_bar.update(1)
            overall_progress.update(1)

        ticker_bar.close()
        print(f"✅ Successfully finalized {ticker}: {ticker_counts[ticker]}/{quota} Q&As collected.")

        # Checkpoint current progress so completed tickers are never lost
        checkpoint_base = f"{output_base_path}_checkpoint_{ticker.lower()}"
        save_dataset_artifacts(golden_dataset, checkpoint_base)
        print(f"💾 Checkpoint saved after {ticker}: {checkpoint_base}.parquet")

    overall_progress.close()

    # 4. Final Export
    target_base = f"{output_base_path}_golden_set"
    save_dataset_artifacts(golden_dataset, target_base)

    print(f"\n=======================================================")
    print(f"🎉 Golden Dataset Generation Complete!")
    print(f"📊 Final Distribution: {ticker_counts} (Total: {len(golden_dataset)})")
    print(f"💾 Parquet: {target_base}.parquet")
    print(f"💾 JSONL:   {target_base}.jsonl")
    print(f"💾 JSON:    {target_base}.json (ready for evaluate_rag.py --dataset)")
    print(f"💾 CSV:     {target_base}.csv")
    print(f"=======================================================\n")

    return pd.DataFrame(golden_dataset)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Golden Evaluation Dataset sequentially (DELL -> MSFT -> ODFL).")
    parser.add_argument("--input", type=str, default="data/raw/transcripts.parquet", help="Path to input Parquet file")
    parser.add_argument("--output", type=str, default="eval_output/golden_dataset", help="Base path for exports")
    parser.add_argument("--model", type=str, default="openai/gpt-oss-120b", help="Groq model (default: llama-3.1-8b-instant)")
    parser.add_argument("--sample_size", type=int, default=30, help="Total sample size across tickers (default: 30, 10 each)")
    parser.add_argument("--cooldown", type=float, default=3.5, help="Cooldown in seconds between API requests (default: 3.5s)")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    execute_golden_set_generation(
        input_parquet_path=args.input,
        output_base_path=args.output,
        text_column="structured_content",
        provider="groq",
        model_name=args.model,
        target_sample_size=args.sample_size,
        cooldown_period=args.cooldown
    )
