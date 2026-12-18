# Reference check for the journal paper

Every entry in `src/python/report/build_journal_paper.py` (REFS) was checked on 2026-12-06 against the
records below. Fields that could not be confirmed were left out rather than guessed.

| # | Reference | Checked against | Notes |
|---|---|---|---|
| 1 | Murugan & Mohamed Ismail, WEVJ 16(1):28, 2025 | MDPI article page; PDF in repo root | Table 4 values quoted in the paper were read from the PDF text (`extracted_paper_text.txt`) |
| 2 | Ploeg et al., ITSC 2011, pp. 260–265 | IEEE record via BVB catalogue; TU/e portal | DOI 10.1109/ITSC.2011.6082981 |
| 3 | Ploeg, Semsar-Kazerooni, Lijster, van de Wouw, Nijmeijer, T-ITS 16(1):488–497, 2015 | researchr/DBLP, TU/e portal | `related_work.md` listed different co-authors; corrected here |
| 4 | Öncü et al., T-ITS 15(4):1527–1537, 2014 | TU/e portal, Peeref | |
| 5 | Naus et al., TVT 59(9):4268–4279, 2010 | TU/e portal, ISC record | |
| 6 | Swaroop & Hedrick, TAC 41(3):349–357, 1996 | Scilit, ISC record | |
| 7 | Feng et al., Annu. Rev. Control 47, 2019 | Bohrium record, citing arXiv paper | Page range not confirmed (sources disagree), so it is omitted |
| 8 | Alsuhaim et al., TVT 70(12):12691–12702, 2021 | DBLP, author PDF (Clemson) | |
| 9 | Böhm et al., arXiv:2604.01795 (ECC 2026) | arXiv abstract page | Only abstract-level content is used in the paper |
| 10 | Rezaee et al., T-ITS 25(6):4964–4976, 2024 | DOI resolver, Imperial and Trieste repositories | |
| 11 | Wu, Lin & Eskandarian, IEEE Access 7:93558–93568, 2019 | VTechWorks, DOAJ | |
| 12 | Lyons, Boldrer & Ferranti, TVT 75(3):3888–3903, 2026 | arXiv 2411.04789 v2 page, TU Delft repository | |
| 13 | Mandal et al., EWSN 2023, pp. 285–288 | researchr, EWSN PDF | |
| 14 | Ozkan & Ma, arXiv:2201.11859 | arXiv, NSF PAR | |
| 15 | Shalev-Shwartz et al., arXiv:1708.06374 | arXiv | |
| 16 | Dey et al., T-ITS 17(2):491–509, 2016 | TRID, Loughborough catalogue | |
| 17 | Gilbert, BSTJ 39(5):1253–1265, 1960 | Nokia Bell Labs page, Scilit | |
| 18 | Bar-Shalom, Li & Kirubarajan, Wiley 2001 | standard textbook | |
| 19 | Nise, 8th ed., Wiley 2019 | course textbook | |
| 20 | Rajamani, 2nd ed., Springer 2012 | standard textbook | |
| 21 | Zhang, Kong, Xing, Luo, Jiang, Zhu, WEVJ 17(10):499, 2026 | MDPI listing in search index; ScholarBro record | MDPI blocks automated reading. Authors and DOI from ScholarBro; volume, issue and article number from the MDPI listing. Only abstract-level content is used (discrete fallback modes, takeover request; no Kalman gating mentioned) |

Not cited because the check was incomplete: Zhang, Liang & Zhang (IEEE Access 2020, radar-fault ACC) and
Zhang et al. (TVT 2024, distributionally robust platooning). Both appear in `related_work.md` but were not
re-verified for this paper.

Added after the first submission draft (checked 2026-12-18):

| # | Reference | Checked against | Notes |
|---|---|---|---|
| 22 | Elliott, BSTJ 42(5):1977-1997, 1963 | Nokia Bell Labs record, Scilit | DOI 10.1002/j.1538-7305.1963.tb00955.x |
| 23 | Singer, IEEE TAES AES-6(4):473-483, 1970 | Scilit, ISC record | DOI 10.1109/TAES.1970.310128 |
| 24 | Blom and Bar-Shalom, IEEE TAC 33(8):780-783, 1988 | TU Delft repository | DOI 10.1109/9.1299 |

Note (2026-12-18): the 6-page paper no longer cites Mandal et al. (EWSN 2023), Ozkan and Ma (arXiv 2022) or
Shalev-Shwartz et al. (arXiv 2017); the numbers in the paper's reference list therefore differ from the numbering
above. Every reference the paper does cite is in this file.
