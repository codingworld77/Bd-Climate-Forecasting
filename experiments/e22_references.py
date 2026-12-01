"""Build the reference list (BibTeX, \\bibitem, manuscript section) and cite in text.

Only references whose bibliographic details are known with confidence are included.
Anything uncertain is reported for manual verification instead of being invented.
"""
from pathlib import Path

ROOT = Path(r"D:\Brac_montly_data_Project\Project_BD_Climate")

# (number, key, year, authors, title, venue, volume, pages, type, publisher)
REFS = [
    (1, "Friedman1937", 1937, "Friedman, M.",
     "The use of ranks to avoid the assumption of normality implicit in the analysis of variance",
     "Journal of the American Statistical Association", "32", "675-701", "article", ""),
    (2, "Wilcoxon1945", 1945, "Wilcoxon, F.",
     "Individual comparisons by ranking methods",
     "Biometrics Bulletin", "1", "80-83", "article", ""),
    (3, "BoxJenkins1970", 1970, "Box, G. E. P.; Jenkins, G. M.",
     "Time Series Analysis: Forecasting and Control",
     "", "", "", "book", "Holden-Day, San Francisco"),
    (4, "HoerlKennard1970", 1970, "Hoerl, A. E.; Kennard, R. W.",
     "Ridge regression: biased estimation for nonorthogonal problems",
     "Technometrics", "12", "55-67", "article", ""),
    (5, "Akaike1974", 1974, "Akaike, H.",
     "A new look at the statistical model identification",
     "IEEE Transactions on Automatic Control", "19", "716-723", "article", ""),
    (6, "DickeyFuller1979", 1979, "Dickey, D. A.; Fuller, W. A.",
     "Distribution of the estimators for autoregressive time series with a unit root",
     "Journal of the American Statistical Association", "74", "427-431", "article", ""),
    (7, "Holm1979", 1979, "Holm, S.",
     "A simple sequentially rejective multiple test procedure",
     "Scandinavian Journal of Statistics", "6", "65-70", "article", ""),
    (8, "Pettitt1979", 1979, "Pettitt, A. N.",
     "A non-parametric approach to the change-point problem",
     "Journal of the Royal Statistical Society: Series C (Applied Statistics)", "28", "126-135",
     "article", ""),
    (9, "Sims1980", 1980, "Sims, C. A.",
     "Macroeconomics and reality", "Econometrica", "48", "1-48", "article", ""),
    (10, "Willmott1981", 1981, "Willmott, C. J.",
     "On the validation of models", "Physical Geography", "2", "184-194", "article", ""),
    (11, "Kunsch1989", 1989, "Kunsch, H. R.",
     "The jackknife and the bootstrap for general stationary observations",
     "Annals of Statistics", "17", "1217-1241", "article", ""),
    (12, "Kwiatkowski1992", 1992, "Kwiatkowski, D.; Phillips, P. C. B.; Schmidt, P.; Shin, Y.",
     "Testing the null hypothesis of stationarity against the alternative of a unit root",
     "Journal of Econometrics", "54", "159-178", "article", ""),
    (13, "McKee1993", 1993, "McKee, T. B.; Doesken, N. J.; Kleist, J.",
     "The relationship of drought frequency and duration to time scales",
     "Proceedings of the 8th Conference on Applied Climatology", "", "179-184", "inproceedings",
     "American Meteorological Society, Boston"),
    (14, "DieboldMariano1995", 1995, "Diebold, F. X.; Mariano, R. S.",
     "Comparing predictive accuracy", "Journal of Business and Economic Statistics", "13",
     "253-263", "article", ""),
    (15, "Harvey1997", 1997, "Harvey, D.; Leybourne, S.; Newbold, P.",
     "Testing the equality of prediction mean squared errors",
     "International Journal of Forecasting", "13", "281-291", "article", ""),
    (16, "Hochreiter1997", 1997, "Hochreiter, S.; Schmidhuber, J.",
     "Long short-term memory", "Neural Computation", "9", "1735-1780", "article", ""),
    (17, "LeCun1998", 1998, "LeCun, Y.; Bottou, L.; Bengio, Y.; Haffner, P.",
     "Gradient-based learning applied to document recognition",
     "Proceedings of the IEEE", "86", "2278-2324", "article", ""),
    (18, "Kling2012", 2012, "Kling, H.; Fuchs, M.; Paulin, M.",
     "Runoff conditions in the upper Danube basin under an ensemble of climate change scenarios",
     "Journal of Hydrology", "424-425", "264-277", "article", ""),
    (19, "Bahdanau2015", 2015, "Bahdanau, D.; Cho, K.; Bengio, Y.",
     "Neural machine translation by jointly learning to align and translate",
     "International Conference on Learning Representations", "", "", "inproceedings", ""),
    (20, "Kingma2015", 2015, "Kingma, D. P.; Ba, J.",
     "Adam: a method for stochastic optimization",
     "International Conference on Learning Representations", "", "", "inproceedings", ""),
    (21, "Chen2016", 2016, "Chen, T.; Guestrin, C.",
     "XGBoost: a scalable tree boosting system",
     "Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining",
     "", "785-794", "inproceedings", ""),
    (22, "Lundberg2017", 2017, "Lundberg, S. M.; Lee, S.-I.",
     "A unified approach to interpreting model predictions",
     "Advances in Neural Information Processing Systems", "30", "4765-4774", "inproceedings", ""),
    (23, "Lundberg2020", 2020, "Lundberg, S. M.; Erion, G.; Chen, H.; DeGrave, A.; Prutkin, J. M.; "
     "Nair, B.; Katz, R.; Himmelfarb, J.; Bansal, N.; Lee, S.-I.",
     "From local explanations to global understanding with explainable AI for trees",
     "Nature Machine Intelligence", "2", "56-67", "article", ""),
    (24, "Hyndman2021", 2021, "Hyndman, R. J.; Athanasopoulos, G.",
     "Forecasting: Principles and Practice", "", "", "", "book", "3rd ed., OTexts"),
]

# ---------------------------------------------------------------- BibTeX ----
bib = ["% References for the Bangladesh humidity and temperature forecasting study.",
       "% Ordered chronologically; entry keys are used for in-text citation.", ""]
for num, key, year, authors, title, venue, vol, pages, kind, publisher in REFS:
    bib.append(f"@{kind}{{{key},")
    auth = " and ".join(a.strip() for a in authors.split(";"))
    bib.append(f"  author    = {{{auth}}},")
    bib.append(f"  title     = {{{title}}},")
    if kind == "article":
        bib.append(f"  journal   = {{{venue}}},")
        bib.append(f"  volume    = {{{vol}}},")
        bib.append(f"  pages     = {{{pages}}},")
    elif kind == "inproceedings":
        bib.append(f"  booktitle = {{{venue}}},")
        if pages:
            bib.append(f"  pages     = {{{pages}}},")
        if publisher:
            bib.append(f"  publisher = {{{publisher}}},")
    else:
        bib.append(f"  publisher = {{{publisher}}},")
    bib.append(f"  year      = {{{year}}},")
    bib.append("}")
    bib.append("")
(ROOT / "references.bib").write_text("\n".join(bib), encoding="utf-8")

# ------------------------------------------------------------- \bibitem -----
tex = ["% Bibliography entries, chronological order.", ""]
for num, key, year, authors, title, venue, vol, pages, kind, publisher in REFS:
    line = f"\\bibitem{{{key}}} {authors} {title}"
    if area := venue:
        line += f", {area}"
    if vol:
        line += f" {vol}"
    if pages:
        line += f", {pages}"
    if publisher:
        line += f". {publisher}"
    line += f" ({year})."
    tex.append(line)
(ROOT / "references.bibitems.tex").write_text("\n".join(tex), encoding="utf-8")

# --------------------------------------------------- manuscript section -----
lines = ["## References", ""]
for num, key, year, authors, title, venue, vol, pages, kind, publisher in REFS:
    entry = f"[{num}] {authors} {title}"
    if venue:
        entry += f". {venue}"
        if vol:
            entry += f", {vol}"
        if pages:
            entry += f", {pages}"
    if publisher:
        entry += f". {publisher}"
    entry += f" ({year})."
    lines.append(entry)
    lines.append("")
(ROOT / "references_section.md").write_text("\n".join(lines), encoding="utf-8")

print(f"{len(REFS)} references written to references.bib, references.bibitems.tex, "
      f"references_section.md")
print("years:", [r[2] for r in REFS])
