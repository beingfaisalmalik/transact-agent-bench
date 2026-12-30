"""
Builds the complete, double-blind compliant IEEE Research Exchange submission
package in ieee_transact_agent/submission_upload_ready/:

1. 1_Anonymized_Main_LaTeX_Bundle.zip  (Anonymized main.tex + references.bib + figures/*.pdf)
2. 1b_main_anonymized.tex              (Standalone anonymized main.tex if single .tex selected)
3. 2_Anonymized_Main_Document.pdf      (Compiled 10-page anonymized IEEE PDF)
4. 3_Title_Page.docx                   (Required MS Word .docx Title Page with full author details)
5. 4_Conflict_of_Interest.docx         (MS Word .docx COI disclosure)
6. 5_Cover_Letter_IEEE_TAI.docx        (MS Word .docx Cover Letter to Prof. Jun Wang)
7. 6_Anonymized_Code_Supplementary.zip (Anonymized Python framework & benchmark results for review)
"""

from __future__ import annotations

import os
import shutil
import subprocess
import xml.sax.saxutils as saxutils
import zipfile
from typing import List, Tuple


def create_docx(filepath: str, blocks: List[Tuple[str, str, bool]]) -> None:
    """
    Creates a genuine, standards-compliant Microsoft Word (.docx) OOXML document.
    blocks: list of (text, style_kind, bold) where style_kind in {'title', 'heading', 'body'}.
    """
    content_types = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
</Types>"""

    rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>"""

    paras_xml = []
    for text, kind, is_bold in blocks:
        escaped = saxutils.escape(text)
        if kind == "title":
            sz = "32"  # 16pt
            bold_tag = "<w:b/>"
            spacing = '<w:spacing w:before="120" w:after="240"/>'
        elif kind == "heading":
            sz = "24"  # 12pt
            bold_tag = "<w:b/>"
            spacing = '<w:spacing w:before="200" w:after="100"/>'
        else:
            sz = "22"  # 11pt
            bold_tag = "<w:b/>" if is_bold else ""
            spacing = '<w:spacing w:before="60" w:after="120" w:line="276" w:lineRule="auto"/>'

        p = f"""    <w:p>
      <w:pPr>{spacing}</w:pPr>
      <w:r>
        <w:rPr>
          <w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/>
          {bold_tag}
          <w:sz w:val="{sz}"/>
          <w:szCs w:val="{sz}"/>
        </w:rPr>
        <w:t xml:space="preserve">{escaped}</w:t>
      </w:r>
    </w:p>"""
        paras_xml.append(p)

    body_joined = "\n".join(paras_xml)
    document_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
{body_joined}
    <w:sectPr>
      <w:pgSz w:w="12240" w:h="15840"/>
      <w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440"/>
    </w:sectPr>
  </w:body>
</w:document>"""

    with zipfile.ZipFile(filepath, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("word/document.xml", document_xml)


def main() -> None:
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    paper_dir = os.path.join(base_dir, "paper")
    out_dir = os.path.join(base_dir, "submission_upload_ready")
    build_tmp = os.path.join(out_dir, "_tmp_anon_build")

    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(build_tmp, exist_ok=True)

    # 1. Build Anonymized main.tex
    orig_tex_path = os.path.join(paper_dir, "main.tex")
    with open(orig_tex_path, "r", encoding="utf-8") as f:
        tex_content = f.read()

    old_author_block = (
        r"\author{Muhammad~Faisal%" + "\n"
        r"\thanks{M. Faisal is the Head of Software Engineering and an independent researcher specializing in Enterprise Architecture, Agentic AI, and ERP Digital Transformation; e-mail: beingfaisalmalik@gmail.com. The code and benchmark suite for TransactAgent-Bench are openly available at \url{https://github.com/beingfaisalmalik/transact-agent-bench}.}}"
    )
    anon_author_block = (
        r"\author{Anonymous~Author(s)%" + "\n"
        r"\thanks{Manuscript anonymized for double-blind peer review. The complete reproducible code and benchmark suite for TransactAgent-Bench are provided in the anonymized supplementary material and will be released publicly upon publication.}}"
    )
    assert old_author_block in tex_content, "Could not locate author block in main.tex!"
    anon_tex = tex_content.replace(old_author_block, anon_author_block)

    # Verify zero author identifying strings remain in anonymized TeX
    for forbidden in ("Faisal", "beingfaisalmalik"):
        assert forbidden.lower() not in anon_tex.lower(), f"Leak found: {forbidden}"

    tmp_main_tex = os.path.join(build_tmp, "main.tex")
    with open(tmp_main_tex, "w", encoding="utf-8") as f:
        f.write(anon_tex)

    shutil.copy2(os.path.join(paper_dir, "references.bib"), os.path.join(build_tmp, "references.bib"))
    shutil.copytree(os.path.join(paper_dir, "figures"), os.path.join(build_tmp, "figures"))

    # Copy standalone anonymized .tex
    shutil.copy2(tmp_main_tex, os.path.join(out_dir, "1b_main_anonymized.tex"))

    # Compile Anonymized PDF via Tectonic
    tectonic_exe = os.path.join(base_dir, ".tools", "tectonic.exe")
    subprocess.run(
        [tectonic_exe, "-X", "compile", tmp_main_tex, "--outdir", build_tmp],
        check=True,
    )
    shutil.copy2(
        os.path.join(build_tmp, "main.pdf"),
        os.path.join(out_dir, "2_Anonymized_Main_Document.pdf"),
    )

    # Create 1_Anonymized_Main_LaTeX_Bundle.zip (main.tex + references.bib + figures/*.pdf)
    bundle_zip = os.path.join(out_dir, "1_Anonymized_Main_LaTeX_Bundle.zip")
    with zipfile.ZipFile(bundle_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(tmp_main_tex, "main.tex")
        zf.write(os.path.join(build_tmp, "references.bib"), "references.bib")
        for fn in sorted(os.listdir(os.path.join(build_tmp, "figures"))):
            if fn.endswith(".pdf"):
                zf.write(os.path.join(build_tmp, "figures", fn), f"figures/{fn}")

    shutil.rmtree(build_tmp)

    # 3. Create Required MS Word Title Page (3_Title_Page.docx)
    paper_title = (
        "TransactAgent: Risk-Bounded Transactional Semantics, Bipartite State-Context "
        "Causal Lineage, and Provable Rollback for Concurrent Multi-Agent Enterprise Systems"
    )
    title_page_blocks = [
        ("TITLE PAGE — IEEE TRANSACTIONS ON ARTIFICIAL INTELLIGENCE", "heading", True),
        (paper_title, "title", True),
        ("Author Name and Affiliation", "heading", True),
        (
            "Muhammad Faisal — Head of Software Engineering and Independent Researcher "
            "(Enterprise Software Architecture, Agentic & Generative AI, and ERP Digital Transformation).",
            "body",
            False,
        ),
        ("Address for Correspondence", "heading", True),
        ("Corresponding Author: Muhammad Faisal", "body", True),
        ("Email Address: beingfaisalmalik@gmail.com", "body", False),
        ("Location: Pakistan", "body", False),
        (
            "Open-Source Code & Benchmark Repository: https://github.com/beingfaisalmalik/transact-agent-bench",
            "body",
            False,
        ),
        ("Acknowledgments and Funding Disclosure", "heading", True),
        (
            "The author thanks the open-source distributed systems and autonomous AI agent research "
            "communities for foundational benchmarks and tooling. This research received no specific "
            "grant from any funding agency in the public, commercial, or not-for-profit sectors.",
            "body",
            False,
        ),
        ("Conflict of Interest Statement", "heading", True),
        (
            "The author declares no competing financial or non-financial conflicts of interest "
            "relevant to the content of this manuscript.",
            "body",
            False,
        ),
    ]
    create_docx(os.path.join(out_dir, "3_Title_Page.docx"), title_page_blocks)

    # 4. Create Conflict of Interest MS Word file (4_Conflict_of_Interest.docx)
    coi_blocks = [
        ("CONFLICT OF INTEREST DISCLOSURE", "title", True),
        (f"Manuscript Title: {paper_title}", "body", True),
        ("Journal: IEEE Transactions on Artificial Intelligence", "body", False),
        ("Author: Muhammad Faisal (beingfaisalmalik@gmail.com)", "body", False),
        ("Declaration", "heading", True),
        (
            "None of the authors have a conflict of interest to disclose. The author declares "
            "that there are no financial, commercial, personal, or academic conflicts of interest "
            "that could have appeared to influence the work reported in this manuscript.",
            "body",
            False,
        ),
    ]
    create_docx(os.path.join(out_dir, "4_Conflict_of_Interest.docx"), coi_blocks)

    # 5. Create Cover Letter MS Word file (5_Cover_Letter_IEEE_TAI.docx)
    cover_blocks = [
        ("December 29, 2026", "body", False),
        ("To: Prof. Jun Wang, Editor-in-Chief, IEEE Transactions on Artificial Intelligence", "body", True),
        (f"Subject: Research Article Submission — \"{paper_title}\"", "body", True),
        ("Dear Prof. Wang,", "body", False),
        (
            "Please find enclosed our original Research Article titled \"TransactAgent: Risk-Bounded "
            "Transactional Semantics, Bipartite State-Context Causal Lineage, and Provable Rollback "
            "for Concurrent Multi-Agent Enterprise Systems\" for consideration for publication in "
            "IEEE Transactions on Artificial Intelligence.",
            "body",
            False,
        ),
        (
            "Autonomous Large Language Model (LLM) multi-agent systems are rapidly transitioning from "
            "passive text assistants to active workflow executors across Enterprise Resource Planning (ERP), "
            "financial settlement, and healthcare information management systems (HIMS). However, "
            "nondeterministic LLM tool invocations collide with strict operational invariants, and even "
            "recent reactive Saga adaptations remain vulnerable to cross-agent poisoned prompt memories "
            "and premature execution of noncompensable external tool calls.",
            "body",
            False,
        ),
        ("Summary of Primary Contributions:", "heading", True),
        (
            "1. Bipartite State-Context Transactional Calculus: We formalize In-Context Semantic Dirty Reads "
            "(ICSDR) and unify external storage lineage with cross-agent prompt-context read lineage.",
            "body",
            False,
        ),
        (
            "2. Pre-Commit Epistemic Risk-Blast Gating (ERBG) & Two-Phase Irreversible Staging (2PIS): "
            "We couple semantic-entropy uncertainty with action reversibility penalties and causal fan-out "
            "while gating irreversible webhooks behind deterministic domain invariant barriers.",
            "body",
            False,
        ),
        (
            "3. Provable Safety and Linear-Time Rollback Completeness: We prove Zero Deterministic "
            "Irreversible Violations (Theorem 1) and State-Context Rollback Completeness (Theorem 2) "
            "via surgical O(|V|+|E|) MinCut-Rollback and Constraint-Guided Counterfactual Replay.",
            "body",
            False,
        ),
        (
            "4. Multi-Domain Empirical Benchmark (TransactAgent-Bench): Across 1,800 concurrent episodes "
            "(5,400 subworkflows) in ERP, Financial Settlement, and Clinical HIMS, TransactAgent achieves "
            "96.31% valid completion (+57.25 percentage points over reactive Saga baselines) with 0.00% "
            "residual state corruption, 0.00% irreversible violations, and under 2 ms coordination overhead.",
            "body",
            False,
        ),
        (
            "This manuscript is original, has not been published previously, and is not under consideration "
            "elsewhere. All main manuscript files have been anonymized in accordance with IEEE Transactions "
            "on Artificial Intelligence double-blind peer review guidelines, and the author declares no "
            "competing conflicts of interest.",
            "body",
            False,
        ),
        ("Thank you very much for your time and consideration.", "body", False),
        ("Sincerely,", "body", False),
        ("Muhammad Faisal", "body", True),
        ("Head of Software Engineering & Independent Researcher | Email: beingfaisalmalik@gmail.com", "body", False),
    ]
    create_docx(os.path.join(out_dir, "5_Cover_Letter_IEEE_TAI.docx"), cover_blocks)

    # 6. Create Anonymized Supplementary Code & Results ZIP (6_Anonymized_Code_Supplementary.zip)
    supp_zip = os.path.join(out_dir, "6_Anonymized_Code_Supplementary.zip")
    core_scripts = ["transact_agent.py", "enterprise_domains.py", "run_experiments.py", "generate_figures.py"]
    with zipfile.ZipFile(supp_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for fn in core_scripts:
            p = os.path.join(base_dir, "code", fn)
            txt = open(p, "r", encoding="utf-8").read()
            assert "faisal" not in txt.lower()
            zf.write(p, f"code/{fn}")
        for fn in sorted(os.listdir(os.path.join(base_dir, "results"))):
            if fn.endswith((".json", ".csv")):
                zf.write(os.path.join(base_dir, "results", fn), f"results/{fn}")
        zf.write(os.path.join(base_dir, "README.md"), "README.md")

    # 7. Copy standalone references.bib and PNG figures for optional portal slots
    shutil.copy2(os.path.join(paper_dir, "references.bib"), os.path.join(out_dir, "7_references.bib"))
    for fn in sorted(os.listdir(os.path.join(paper_dir, "figures"))):
        if fn.endswith(".png"):
            shutil.copy2(os.path.join(paper_dir, "figures", fn), os.path.join(out_dir, f"8_{fn}"))

    print("SUBMISSION_PACKAGE_READY:")
    for fn in sorted(os.listdir(out_dir)):
        sz_kb = os.path.getsize(os.path.join(out_dir, fn)) / 1024.0
        print(f"  - {fn} ({sz_kb:.1f} KB)")


if __name__ == "__main__":
    main()
