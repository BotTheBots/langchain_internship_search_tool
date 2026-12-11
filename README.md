# Langchain AI Job Search – Internship Agent

A chat agent that finds **real** internships on Adzuna and saves them to the
Google Sheet "Langchain AI Job Search".

## How it works
1. You type a request, e.g. `5 marketing internships in Chicago`.
2. gpt-4o-mini (through LangChain) turns your message into structured search settings.
3. The Adzuna API is searched. Only postings with "intern" or "internship" in the title are kept.
4. Internships already shown are skipped. They are remembered in `seen_jobs.json`.
5. Each new internship is added as a row under the headers in row 1 of the sheet.

## Files
| File | Purpose |
|---|---|
| `internship_agent.py` | The program |
| `.env` | Adzuna + OpenAI keys and the Sheet ID (keep this private) |
| `credentials.json` | Google OAuth client ID and secret (keep this private) |
| `token.json` | Created after your first Google login |
| `seen_jobs.json` | Memory of internships already shown. Delete it to start over |
| `requirements.txt` | Python packages |

## One-time Google Cloud setup
In the Google Cloud project that owns your OAuth client:
1. **APIs & Services → Library**: enable the **Google Sheets API**.
2. **OAuth consent screen → Audience/Test users**: add your Gmail address.
3. The OAuth client must be the **Desktop app** type. If yours is "Web application",
   create a new Desktop app client and put its ID and secret in `credentials.json`.

## Run it (in the VS Code terminal)
```bash
cd "/Users/botondvasvary/Desktop/AdvPython/Langchain Job Search"
source .venv/bin/activate          # turn on the virtual environment
python internship_agent.py
```
The first time you run it, a browser window asks you to log in to Google. Choose
**Allow**. If you see "Google hasn't verified this app", click **Continue**.

To rebuild the virtual environment from scratch:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Salaries
Adzuna *guesses* a salary for most postings, and those guesses are often wrong.
The agent only uses salaries the employer actually posted. Guessed ones show as
"Not listed". A minimum-salary search ("above 75000") only returns jobs whose
lowest posted salary is at least that amount.

## Column matching
The program reads your row 1 headers and matches each one to a piece of job data
using `COLUMN_KEYWORDS` in `internship_agent.py`. For example, "Job Title" gets the
title and "Link" gets the URL. Columns it can't match, such as "Notes", are left
blank. The headers are printed at startup so you can check them.
