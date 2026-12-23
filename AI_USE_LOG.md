# AI-use log

| Date | Tool | What it did | What I checked or changed |
|---|---|---|---|
| Dec 18-20 | Claude | Literature search and reading (OAPL, GGPO, BAPO, SORL, KARL, MRPD); project design | Read the summaries; chose the two questions, budget and deadline |
| Dec 20 | Claude | Wrote the pipeline code and unit tests in this repo | Ran tests and all GPU runs myself; _fill in what you verified_ |
| Dec 20 | Claude | Created the GitHub repo, launched the RunPod pod, ran the GPU check, fixed an out-of-memory bug in the trainer, started the run chain | _fill in what you verified_ |
| Dec 20 | Claude | Drafted `report/report.tex` (introduction, related work, method, setup, pilot) before results existed; results sections left as red placeholders | _fill in what you rewrote and which cited numbers you checked_ |
| Dec 20-21 | Claude | Monitored the runs, logged every run with an analysis in the analysis sheet, extended the learning-rate grid twice (5e-4 for all arms; 2.5e-3 for imitation) | _fill in what you verified_ |
| Dec 21 | Claude | Split-leakage audit, three-seed statistics, gain decomposition, tuning-curve figure; wrote the results and conclusion sections of the report; rewrote the README | _fill in what you rewrote_ |
| Dec 21 | Claude | Deployed a second pod, copied data across, ran the search-more control and the OAPL lower-rate check | _fill in what you verified_ |
| Dec 21 | Claude | Implemented the v2 fixes and tests from my written audit instructions; ran the v1 audit script, the 6 pilot runs and the 13 v2 main runs | _fill in what you verified_ |
| Dec 23 | Claude | Ran the 2Wiki, all-positive imitation and warm-start extensions; drew the two v2 figures | _fill in what you verified_ |
| Dec 23 | Claude | Rewrote `report/report.tex` around v1, the audit, v2 and the extensions, following my outline and style rules; generated Tables 2-5 from the result files | _fill in what you rewrote and which cited claims you checked_ |
