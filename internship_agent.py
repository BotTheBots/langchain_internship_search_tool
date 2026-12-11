"""
Internship Search Agent
-----------------------
A chat program that:
  1. Reads what you type (e.g. "data analyst internships in Chicago").
  2. Uses OpenAI gpt-4o-mini (through LangChain) to turn your message into
     structured search settings (keywords, location, country, how many).
  3. Searches the Adzuna job API for REAL internship postings.
  4. Skips any internship it has already shown you (memory in seen_jobs.json).
  5. Adds each new internship as a new row in the Google Sheet
     "Langchain AI Job Search", following the column headers in row 1.

The AI never writes job data itself - every internship comes straight from
Adzuna, so nothing can be made up.
"""

import json
import os
import re
from datetime import date
from itertools import zip_longest

import gspread
import requests
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
load_dotenv()  # reads the keys from the .env file

ADZUNA_APP_ID = os.getenv("ADZUNA_APP_ID")
ADZUNA_APP_KEY = os.getenv("ADZUNA_APP_KEY")
GOOGLE_SHEET_ID = os.getenv("GOOGLE_SHEET_ID")

MEMORY_FILE = "seen_jobs.json"

# Each header in row 1 of the sheet is matched to one piece of job data
# using these keywords (not case sensitive). Edit this if you rename a column.
# Order matters: the first match wins, so "title" (which matches "job") is last.
COLUMN_KEYWORDS = {
    "job_id": ["id"],
    "description": ["description", "summary", "details"],
    "date_posted": ["posted", "created"],
    "date_added": ["added", "found", "searched"],
    "url": ["link", "url", "apply", "website"],
    "salary_min": ["min"],
    "salary_max": ["max"],
    "salary": ["salary", "pay", "compensation", "wage"],
    "company": ["company", "employer", "organization"],
    "location": ["location", "city", "where"],
    "category": ["category", "industry", "field"],
    "contract": ["contract", "type", "schedule"],
    "search": ["search", "query", "keyword"],
    "title": ["title", "position", "role", "internship", "job"],
}


# ---------------------------------------------------------------------------
# Structured output: what the AI must return for every user message
# ---------------------------------------------------------------------------
class SearchRequest(BaseModel):
    """Search settings pulled out of the user's chat message."""

    wants_search: bool = Field(
        description="True if the user wants internships searched, False for small talk or questions."
    )
    keywords: list[str] = Field(
        default_factory=list,
        description="One short search word per job field the user names, e.g. ['finance'] or, for "
        "'Finance or MIS major', ['finance', 'information systems']. Spell out abbreviations. "
        "Do not include the industry or the word intern. Empty list if no field given.",
    )
    title_words: list[str] = Field(
        default_factory=list,
        description="Short root words for ALL the job fields; the job TITLE must contain at least one. "
        "Use singular roots (they match longer words) and only words specific to the field, e.g. "
        "finance -> ['financ', 'accounting', 'fp&a', 'treasury'], "
        "MIS -> ['information system', 'information technology', 'business analy', 'systems analy', 'erp'], "
        "data analyst -> ['data analy', 'analytics', 'business analy', 'business intelligence'], "
        "software engineering -> ['software', 'developer', 'programm'] (not 'engineer', which also matches mechanical). "
        "Empty list if the user did not name a field.",
    )
    industry_words: list[str] = Field(
        default_factory=list,
        description="Industry the user wants, as short singular roots, e.g. aviation or airlines -> "
        "['aviation', 'airline', 'airport', 'aerospace', 'aircraft']. Empty list if no industry given.",
    )
    min_salary: int = Field(
        default=0,
        description="Minimum yearly salary the user asked for, e.g. 75000. 0 if not mentioned.",
    )
    location: str = Field(default="", description="City or state, empty if not given.")
    country: str = Field(
        default="us",
        description="Two-letter Adzuna country code: us, gb, ca, de, fr, au, in, etc. Default us.",
    )
    number_of_results: int = Field(default=5, description="How many internships to return (1-20). Default 5.")
    reply: str = Field(
        default="",
        description="If wants_search is False, a short friendly reply. Never invent job postings.",
    )


SYSTEM_PROMPT = """You are an internship search assistant.
Read the user's latest message and fill in the search settings.
Only reuse settings from earlier messages when the user clearly refers back to them
("show me more", "same but in Texas", "now only ones over 60k"). If the new message
names a job field, it is a NEW search - even if it is the same field as before - so
only use what the new message says: no old industry, location or salary.
Keep the job field (keywords, title_words) separate from the industry (industry_words):
"finance internships in aviation" -> field finance, industry aviation.
You do NOT write job listings yourself - a job API does that. Never invent internships."""


# ---------------------------------------------------------------------------
# Memory: remember internships already shown so they are never repeated
# ---------------------------------------------------------------------------
def load_memory():
    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE) as f:
            return set(json.load(f))
    return set()


def save_memory(seen):
    with open(MEMORY_FILE, "w") as f:
        json.dump(sorted(seen), f, indent=2)


def memory_keys(job):
    """Two keys per job: the Adzuna ID, and title+company (catches re-posted duplicates)."""
    return {job["job_id"], f"{job['title']}|{job['company']}".lower()}


# ---------------------------------------------------------------------------
# Adzuna job search
# ---------------------------------------------------------------------------
def posted_salary(raw):
    """Return (min, max) salary posted by the employer, or (None, None).

    Adzuna GUESSES a salary for many jobs ("salary_is_predicted" = "1").
    Those guesses are often wrong, so we treat them as "not listed".
    Amounts over 250,000 are Adzuna reading the posting wrong (no intern earns that).
    """
    if raw.get("salary_is_predicted") == "1" or not raw.get("salary_min"):
        return None, None
    if raw["salary_min"] > 250000:
        return None, None
    low = round(raw["salary_min"])
    high = round(raw.get("salary_max") or raw["salary_min"])
    return low, high


def format_salary(low, high):
    if low is None:
        return "Not listed"
    return f"{low:,}" if low == high else f"{low:,} - {high:,}"


def clean_job(raw, search_text):
    """Turn one raw Adzuna result into a simple, flat dictionary."""
    low, high = posted_salary(raw)
    return {
        "job_id": str(raw.get("id", "")),
        "title": raw.get("title", "").strip(),
        "company": raw.get("company", {}).get("display_name", "").strip(),
        "location": raw.get("location", {}).get("display_name", ""),
        "salary": format_salary(low, high),
        "salary_min": low if low is not None else "Not listed",
        "salary_max": high if high is not None else "Not listed",
        "url": raw.get("redirect_url", ""),
        "date_posted": raw.get("created", "")[:10],
        "date_added": date.today().isoformat(),
        "description": raw.get("description", ""),
        "category": raw.get("category", {}).get("label", ""),
        "contract": raw.get("contract_time", "").replace("_", " "),
        "search": search_text,
    }


def contains_any(text, words):
    """True if any word appears in text at the START of a word ("tax" matches "taxes", not "syntax")."""
    return any(re.search(r"\b" + re.escape(word.lower()), text) for word in words)


def matches_request(raw, request):
    """Check a raw Adzuna job against everything the user asked for."""
    title = raw.get("title", "").lower()
    full_text = " ".join([
        title,
        raw.get("company", {}).get("display_name", ""),
        raw.get("description", ""),
    ]).lower()

    # 1. The title must really say intern / internship
    if not re.search(r"\bintern(ship)?s?\b", title):
        return False
    # 2. The title must match the job field (e.g. "finance", not "engineering")
    if request.title_words and not contains_any(title, request.title_words):
        return False
    # 3. The posting must mention the industry (e.g. "aviation")
    if request.industry_words and not contains_any(full_text, request.industry_words):
        return False
    # 4. The salary the employer posted (not Adzuna's guess) must meet the minimum
    if request.min_salary:
        low, _ = posted_salary(raw)
        if low is None or low < request.min_salary:
            return False
    return True


def search_adzuna(request, seen):
    """Return up to request.number_of_results NEW internships from Adzuna.

    Each job field (e.g. finance AND information systems) is searched separately,
    then the results take turns so every field gets a fair share.
    """
    wanted = max(1, min(request.number_of_results, 20))
    if request.keywords and not request.title_words:
        request.title_words = list(request.keywords)  # the title must at least match the field

    found_per_field = [search_one_field(request, field, seen, wanted) for field in request.keywords or [""]]

    new_jobs = []
    for group in zip_longest(*found_per_field):  # 1st finance, 1st MIS, 2nd finance, ...
        for job in group:
            if job and len(new_jobs) < wanted and not (memory_keys(job) & seen):
                seen.update(memory_keys(job))
                new_jobs.append(job)
    return new_jobs


def search_one_field(request, field, seen, wanted, max_pages=5):
    """Search Adzuna for one job field and return up to `wanted` matching, unseen jobs."""
    search_text = f"{field} {' '.join(request.industry_words[:1])} internship {request.location}"
    found_keys = set(seen)
    new_jobs = []

    # Adzuna does not treat "intern" and "internship" as the same word, so search both
    for intern_word in ["intern", "internship"]:
        for page in range(1, max_pages + 1):
            url = f"https://api.adzuna.com/v1/api/jobs/{request.country.lower()}/search/{page}"
            params = {
                "app_id": ADZUNA_APP_ID,
                "app_key": ADZUNA_APP_KEY,
                "results_per_page": 50,
                "what": f"{field} {intern_word}",  # all of these words
                "what_or": " ".join(request.industry_words),  # any of these words
                "where": request.location,
                "sort_by": "date",
                "content-type": "application/json",
            }
            if request.min_salary:
                params["salary_min"] = request.min_salary
            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()
            results = response.json().get("results", [])
            if not results:
                break  # no more pages

            for raw in results:
                if not matches_request(raw, request):
                    continue
                job = clean_job(raw, " ".join(search_text.split()))
                keys = memory_keys(job)
                if keys & found_keys:
                    continue  # already shown before, or already found in this search
                found_keys.update(keys)
                new_jobs.append(job)
                if len(new_jobs) == wanted:
                    return new_jobs

    return new_jobs


# ---------------------------------------------------------------------------
# Google Sheets
# ---------------------------------------------------------------------------
def connect_to_sheet():
    """Log in with Google (a browser window opens the first time) and open the sheet."""
    client = gspread.oauth(
        credentials_filename="credentials.json",
        authorized_user_filename="token.json",
    )
    return client.open_by_key(GOOGLE_SHEET_ID).sheet1


def match_headers(headers):
    """For each header in row 1, find which job field belongs in that column."""
    column_fields = []
    for header in headers:
        name = header.strip().lower()
        field = None
        for key, words in COLUMN_KEYWORDS.items():
            if any(re.search(rf"\b{word}", name) for word in words):
                field = key
                break
        column_fields.append(field)
        if header and field is None:
            print(f"  (Note: column '{header}' has no matching job data and will be left blank)")
    return column_fields


def add_jobs_to_sheet(sheet, column_fields, jobs):
    """Append one row per internship, in the same column order as row 1."""
    rows = [[job.get(field, "") if field else "" for field in column_fields] for job in jobs]
    # table_range="A1" makes new rows start at column A, directly under the last row
    sheet.append_rows(rows, value_input_option="USER_ENTERED", table_range="A1")


# ---------------------------------------------------------------------------
# Chat loop
# ---------------------------------------------------------------------------
def main():
    print("Connecting to Google Sheets...")
    sheet = connect_to_sheet()
    headers = sheet.row_values(1)
    print(f"Sheet columns: {headers}")
    column_fields = match_headers(headers)

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    parser = llm.with_structured_output(SearchRequest)

    seen = load_memory()
    chat_history = [SystemMessage(content=SYSTEM_PROMPT)]

    print("\nInternship Search Agent - type what you're looking for, or 'quit' to exit.")
    print("Example: 5 data analytics internships in Chicago\n")

    while True:
        user_text = input("You: ").strip()
        if user_text.lower() in {"quit", "exit", "q"}:
            break
        if not user_text:
            continue

        chat_history.append(HumanMessage(content=user_text))

        try:
            request = parser.invoke(chat_history)

            if not request.wants_search:
                answer = request.reply or "Tell me what kind of internship you're looking for!"
            else:
                print(f"  Searching Adzuna: field='{request.keywords}', title words={request.title_words}, "
                      f"industry={request.industry_words or 'any'}, location='{request.location or 'anywhere'}' "
                      f"({request.country.upper()}), min salary={request.min_salary or 'none'}")
                jobs = search_adzuna(request, seen)

                if not jobs:
                    answer = "I couldn't find any new internships matching that search. Try broader keywords or a different location."
                    if request.min_salary:
                        answer += (" Note: most internships don't post a salary, and I only count salaries"
                                   " the employer actually posted.")
                else:
                    add_jobs_to_sheet(sheet, column_fields, jobs)
                    save_memory(seen)
                    lines = [f"{i}. {j['title']} - {j['company']} ({j['location']})\n"
                             f"   Salary: {j['salary']}\n   {j['url']}"
                             for i, j in enumerate(jobs, start=1)]
                    answer = (f"I found {len(jobs)} new internship(s) and added them to the Google Sheet:\n"
                              + "\n".join(lines))
        except requests.HTTPError as error:
            # Adzuna said no, e.g. an unsupported country code (don't print the URL: it holds the API key)
            seen = load_memory()
            answer = (f"Sorry, Adzuna couldn't run that search (error {error.response.status_code}). "
                      "Check the country - Adzuna supports us, gb, ca, au, de, fr, in, and a few others.")
        except Exception as error:
            # e.g. bad country code, no internet, API limit reached
            seen = load_memory()  # forget jobs that were found but not saved
            answer = f"Sorry, something went wrong: {error}"

        print(f"\nAgent: {answer}\n")
        chat_history.append(AIMessage(content=answer))


if __name__ == "__main__":
    main()
