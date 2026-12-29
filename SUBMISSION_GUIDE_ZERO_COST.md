# $0 IEEE Publication & Submission Guide — TransactAgent

## 1. Quick 10-Minute Personalization Before Upload
1. **Register a free ORCID iD** at https://orcid.org/register (mandatory for IEEE Author Portal).
2. **Create a public GitHub repo** (e.g. `transact-agent-bench`) and upload `code/`, `results/`, `figures/`, and `README.md`.
3. **Update line 20 of `paper/main.tex`** with your real email address, affiliation, and GitHub link, then recompile:
   ```powershell
   .\.tools\tectonic.exe -X compile .\paper\main.tex --outdir .\paper
   ```

## 2. Step A — Free Official IEEE DOI & Google Scholar Listing ($0 via IEEE TechRxiv)
1. Go to https://www.techrxiv.org and log in with a free IEEE account.
2. Click **Submit a Preprint** and upload `paper/main.pdf`.
3. Copy Title, Abstract, and Keywords from `paper/main.tex`.
4. Subject area: **Computing and Processing -> Artificial Intelligence / Software Engineering**.
5. Within 2–4 business days of moderation, IEEE assigns a citable **DOI** indexed by **Google Scholar**, which you can add directly to LinkedIn's **Publications** section.

## 3. Step B — Peer-Reviewed IEEE Journal Submission ($0 Subscription Track)
- **Primary Target:** *IEEE Transactions on Artificial Intelligence (TAI)* — https://ieee.atyponrex.com/journal/tai-ieee
- **Alternative Targets:** *IEEE Transactions on Services Computing (TSC)* or *IEEE Intelligent Systems*.
- **CRITICAL ($0 Fee Selection):** During submission, select **Traditional / Subscription Publishing** (do NOT select Open Access). Keep page count within the journal's free page limit (8–10 pages) so Author Publication Charges = **$0.00**.
- Upload `paper/main.tex`, `paper/references.bib`, and `paper/figures/*.pdf`, and paste `paper/COVER_LETTER_IEEE.md` into the Cover Letter field.
