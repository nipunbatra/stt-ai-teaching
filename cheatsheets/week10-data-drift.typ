#import "common.typ": *
#show: setup.with(week: 11, topic: "Data Drift & Monitoring")

// ---------- local helpers ----------
#let tiny-note(body) = block(above: 4pt, below: 2pt, text(size: 8pt, fill: palette.muted, body))
#let pc(bad, good) = [#pitfall(bad) \ #check(good)]
#let gap = v(4pt)
#let kv(k, v) = [#text(weight: "bold", fill: palette.navy, k) #v]

#sheet-title(11, [Data Drift & Monitoring], subtitle: [A model is a compressed summary of old data. When the world moves, the summary goes stale — silently.], part: "eng")
#banner[Production data is not training data: log inputs and predictions, compare them to a reference, and act before accuracy collapses.]
#v(3pt)

// =============================== PAGE 1 ===============================
#grid(columns: (1fr, 1fr), gutter: 6mm,
[
  #section-title([1 · Mental model: three things can change])
  #card[
    #table(columns: (auto, auto, 1fr),
      [Drift], [Changed], [Example],
      [*data drift* \ (covariate shift)], [$P(X)$], [more high-mileage cars arrive; new phone cameras],
      [*label drift* \ (prior shift)], [$P(Y)$], [fraud rises from 1 % to 5 % in festival season],
      [*concept drift*], [$P(Y | X)$], [same customer profile, but "premium" now means something else],
    )
    #v(2pt)
    - Data drift is visible *immediately* from inputs alone.
    - Label and concept drift need true labels — which usually arrive late (days to months), or never.
    - Concept drift can hide completely: input histograms look normal while predictions are wrong.
  ]

  #gap
  #section-title([2 · First question: drift or pipeline bug?])
  #card(accent: palette.amber)[
    #table(columns: (1fr, auto, auto),
      [Symptom], [Drift?], [Bug?],
      [feature mean creeps over weeks], [likely], [—],
      [new kinds of users appear gradually], [likely], [—],
      [a feature is suddenly all 0 / all NaN], [—], [likely],
      [values jump 100× overnight (units, ₹ vs paise)], [—], [likely],
      [a new category never seen in training], [maybe], [maybe],
    )
    Sudden + impossible → check the pipeline (schema, joins, units, Week 2 validation) *before* retraining anything.
  ]

  #gap
  #section-title([3 · What to log in production])
  #card(accent: palette.teal)[
    One row per prediction: `timestamp`, `model_version`, input features, `prediction`, `confidence` — and the true `label` when it finally arrives (join on a request id).
    #v(2pt)
    *Reference* = training data (or a stable, trusted recent period). *Current* = a window of production data (a day, a week). Compare every window to the *same* reference, feature by feature.
    ```python
    import pandas as pd
    from scipy.stats import ks_2samp

    weekly = prod.groupby(
        pd.Grouper(key="ts", freq="W"))
    rows = []
    for week, cur in weekly:
        for col in num_cols:
            r, c = ref[col], cur[col]
            rows.append({"week": week, "col": col,
                "psi": psi(r, c),
                "D": ks_2samp(r, c).statistic})
    report = pd.DataFrame(rows)
    alerts = report.query("psi > 0.25")
    ```
  ]
],
[
  #section-title([4 · Which test for which column?])
  #card(accent: palette.blue)[
    #table(columns: (0.95fr, 1.15fr, 0.8fr),
      [Column], [Tool], [Output],
      [numeric], [KS test `ks_2samp`], [$D in [0, 1]$, p],
      [numeric, dashboard], [PSI (binned)], [one score],
      [categorical], [chi-squared `chisquare`], [$chi^2$, p],
      [many columns at once], [Evidently `DataDriftPreset`], [HTML + dict],
      [predictions / confidence], [KS, PSI, class shares], [proxy for $Y$],
      [labelled outcomes], [accuracy, recall… over time], [the real thing],
    )
    *Always plot first:* overlaid histograms (`density=True`) of reference vs current catch most problems in seconds — tests just turn "looks different" into a number.
  ]

  #gap
  #section-title([5 · KS test (numeric features)])
  #card(accent: palette.blue)[
    $D = max_x |F_"ref" (x) - F_"cur" (x)|$ — the biggest vertical gap between the two empirical CDFs. $D = 0$: identical; $D = 1$: no overlap.
    ```python
    from scipy.stats import ks_2samp

    res = ks_2samp(train["km"], prod["km"])
    print(f"D = {res.statistic:.3f}, "
          f"p = {res.pvalue:.2g}")
    ```
    p = "if nothing had changed, how often would a gap this large appear by chance?" Small p → the shift is unlikely to be noise. Rough 5 % critical value: $D_"crit" approx 1.36 sqrt((n+m) / (n m))$.
  ]

  #gap
  #section-title([6 · Chi-squared (categorical features)])
  #card(accent: palette.purple)[
    Training is the fixed *reference*: scale its *shares* to the production size, even when sizes differ.
    ```python
    from scipy.stats import chisquare

    cats = ["Ahmedabad", "Rajkot", "Surat"]
    ref = train["city"].value_counts() \
            .reindex(cats, fill_value=0)
    cur = prod["city"].value_counts() \
            .reindex(cats, fill_value=0)
    f_exp = cur.sum() * ref / ref.sum()
    stat, p = chisquare(f_obs=cur, f_exp=f_exp)
    ```
    #tiny-note[`chi2_contingency(np.vstack([ref, cur]))` treats *both* as samples (homogeneity test): also valid, smaller $chi^2$. Categories unseen in training (expected 0) are drift by themselves — report separately. Merge rare categories so expected counts are ≥ 5.]
  ]
],
)

#pagebreak()
// =============================== PAGE 2 ===============================
#grid(columns: (1fr, 1fr), gutter: 6mm,
[
  #section-title([7 · PSI: Population Stability Index])
  #card(accent: palette.teal)[
    $ "PSI" = sum_("bins" i) (p_(i) - r_(i)) dot ln(p_(i) / r_(i)) $
    $r_i$ = reference share in bin $i$, $p_i$ = current share. Every term is $>= 0$, so bins can't cancel out.
    #table(columns: (auto, 1fr),
      [PSI], [Rule of thumb (banking practice)],
      [< 0.10], [stable — no action],
      [0.10 – 0.25], [moderate shift — investigate, watch closely],
      [> 0.25], [significant shift — act (retrain / recalibrate)],
    )
    ```python
    import numpy as np

    def psi(ref, cur, bins=10, eps=1e-4):
        # bin edges = quantiles of the REFERENCE
        qs = np.linspace(0, 1, bins + 1)[1:-1]
        edges = np.quantile(ref, qs)
        def share(x):
            i = np.searchsorted(edges, x, "right")
            n = np.bincount(i, minlength=bins)
            return np.clip(n / len(x), eps, None)
        r, p = share(ref), share(cur)
        d = p - r
        return float((d * np.log(p / r)).sum())
    ```
    #tiny-note[Quantile bins → each reference bin holds ~10 %; the outer bins are open-ended so production values outside the training range still land somewhere. `eps` avoids $ln 0$ for empty bins. PSI depends on the binning — keep `bins` fixed over time.]
  ]

  #gap
  #section-title([8 · Worked example: has the city mix shifted?], accent: palette.amber)
  #card(accent: palette.amber, fill: soft(palette.amber, amount: 94%))[
    #table(columns: (auto, auto, auto, auto, auto),
      [City], [train], [$r_i$], [prod], [expected],
      [Ahmedabad], [400], [0.40], [100], [$500 times 0.40 = 200$],
      [Rajkot], [350], [0.35], [100], [$500 times 0.35 = 175$],
      [Surat], [250], [0.25], [300], [$500 times 0.25 = 125$],
      [total], [1000], [1.00], [500], [500],
    )
    *Chi-squared* (fixed reference):
    $ chi^2 = 100^2/200 + 75^2/175 + 175^2/125 = 50 + 32.1 + 245 = 327.1 $
    2 degrees of freedom (3 categories − 1) → $p approx 10^(-71)$: definitely not chance.
    #v(2pt)
    *PSI* with $p = (0.2, 0.2, 0.6)$:
    $ 0.139 + 0.084 + 0.306 = 0.53 > 0.25 $ → significant shift. Surat alone contributes 58 % — that is where to look.
    #tiny-note[`chi2_contingency` on the same table gives $chi^2 = 176.4$: smaller, because it also allows the training counts to be noisy.]
  ]

  #gap
  #section-title([9 · Choosing windows and thresholds])
  #card(accent: palette.navy)[
    - *Window size:* too small → noisy scores; too big → slow to notice. Aim for at least a few hundred rows per window (daily if busy, weekly otherwise).
    - *Calibrate "normal":* compute PSI / D between past weeks you *know* were fine; alert only well above that noise level.
    - *Seasonality:* compare December to last December, not to a July training set.
  ]
],
[
  #section-title([10 · Evidently: all columns in one report])
  #card(accent: palette.blue)[
    `pip install evidently` (≥ 0.7, current API):
    ```python
    from evidently import Report
    from evidently.presets import DataDriftPreset

    report = Report([DataDriftPreset()])
    result = report.run(reference_data=ref_df,
                        current_data=cur_df)
    result.save_html("drift_report.html")
    summary = result.dict()   # for alerts / CI
    ```
    Picks a test per column type and size (e.g. KS / chi-squared for small samples, distance measures for large ones) and flags the dataset if enough columns drift.
    #tiny-note[Older tutorials use `from evidently.report import Report` and `evidently.metric_preset` — that is the legacy (pre-0.7) API. Drop the target column if you only want *input* drift.]
  ]

  #gap
  #section-title([11 · Labels are late: monitor the model's outputs])
  #card(accent: palette.purple)[
    True labels may take weeks (loan defaults) or never come. Meanwhile watch what the model *says*:
    ```python
    proba = model.predict_proba(X_week)
    conf = proba.max(axis=1)        # confidence
    pred = proba.argmax(axis=1)     # class
    ks_2samp(conf_ref, conf)        # conf. drift
    np.bincount(pred, minlength=k) / len(pred)
    ```
    - Predicted-class shares shift → possible *label drift* (test with chi-squared vs. training shares).
    - Mean confidence drops / more borderline scores → inputs look unfamiliar.
    - Label a small random sample by hand each week: the only way to see *concept drift* early.
  ]

  #gap
  #section-title([12 · Many features → false alarms])
  #card(accent: palette.red)[
    50 features, *no real drift*, each tested at $alpha = 0.05$:
    - expected false alarms $= 50 times 0.05 = 2.5$ per window;
    - $P("at least one") = 1 - 0.95^50 approx 0.92$.
    Fixes: Bonferroni ($alpha slash 50 = 0.001$), require drift in *several consecutive* windows, and rank by *effect size* (D, PSI), not p.
    #v(2pt)
    *Big n makes everything "significant":* with 100 000 rows on each side, $D_"crit" approx 0.006$, so a harmless $D = 0.01$ gets $p < 0.05$. Ask "is it large *and* does it matter for the model?"
  ]

  #gap
  #section-title([13 · Label drift: re-tune the threshold (optional)])
  #card(accent: palette.amber)[
    A model trained when fraud was 1 % under-scores fraud in a 5 % world. Multiply its odds by the prior ratio:
    $ "odds"_"new" = "odds"_"old" times (0.05 slash 0.95) / (0.01 slash 0.99) approx 5.2 times "odds"_"old" $
    A score of 0.60 (odds 1.5) becomes $7.8 / 8.8 approx 0.89$ — now above the 0.80 review cut-off. Simpler in practice: re-pick the threshold on recent labelled data.
  ]
],
)

#pagebreak()
// =============================== PAGE 3 ===============================
#grid(columns: (1fr, 1fr), gutter: 6mm,
[
  #section-title([14 · Accuracy alone can mislead])
  #card(accent: palette.amber)[
    After a recession, 95 % of loan applicants truly deserve "reject". A broken model that rejects *everyone* scores 95 % accuracy — higher than last year's honest 81 %. \
    #check[Track per-class recall / precision, calibration, and input drift alongside accuracy.] \
    #check[Compare to the trivial baseline under the *new* class mix.]
  ]

  #gap
  #section-title([15 · When an alert fires: playbook])
  #card(accent: palette.green)[
    + *Bug or world?* Schema, nulls, units, upstream changes (Week 2 checks).
    + *Where?* Rank features by PSI / D; plot the top 3; slice by region, device, source.
    + *Does it hurt?* Label a sample, or wait for labels; compare metrics on recent vs old data.
    + *Act, matched to the drift type:*
    #table(columns: (auto, 1fr),
      [Drift], [Typical action],
      [data, metrics fine], [keep watching; maybe refresh the reference],
      [data, metrics drop], [retrain on recent data; validate on the *latest* period],
      [label], [re-tune decision threshold / recalibrate priors; plan review capacity],
      [concept], [relabel recent data, retrain, maybe new features],
    )
    5. *Record it:* new model version, new reference window, dated note.
  ]

  #gap
  #section-title([16 · Decision guide])
  #card(accent: palette.navy)[
    #table(columns: (1fr, 1fr),
      [If…], […then],
      [one numeric feature], [plot + `ks_2samp` (+ PSI for a dashboard)],
      [one categorical feature], [`chisquare` vs. scaled training shares],
      [tens of columns], [Evidently report each window],
      [labels arrive late], [monitor confidence + predicted-class mix],
      [huge samples], [judge effect size (D, PSI), not p],
      [many features], [Bonferroni or "k windows in a row"],
      [sudden, impossible values], [pipeline bug → fix data, not model],
      [steady seasonal pattern], [compare to the same season last year],
    )
  ]
],
[
  #section-title([17 · Common pitfalls], accent: palette.red)
  #card(accent: palette.red)[
    #pc[Monitoring only accuracy, which needs labels you won't have for weeks.][Monitor inputs + outputs now; metrics when labels land.]
    #v(2pt)
    #pc[Alerting on `p < 0.05` for 50 features every day.][Effect-size thresholds, multiple-testing correction, persistence.]
    #v(2pt)
    #pc[Equal-width PSI bins built on production data.][Quantile bins from the *reference*; fixed across windows; `eps` for empty bins.]
    #v(2pt)
    #pc[`chi2_contingency` described as "comparing against training".][It tests whether *two samples* share a distribution; for a fixed reference use `chisquare` with scaled expected counts.]
    #v(2pt)
    #pc[Retraining the moment anything drifts.][First rule out bugs and check that performance actually dropped.]
    #v(2pt)
    #pc[Assuming stable inputs ⇒ the model is fine.][Concept drift hides in $P(Y | X)$: keep labelling a small sample.]
  ]

  #gap
  #section-title([18 · Words you will meet])
  #card(accent: palette.purple)[
    #kv[Covariate shift:][another name for data drift — $P(X)$ moves.] \
    #kv[Prior shift:][label drift — $P(Y)$ moves while $P(X | Y)$ stays fixed.] \
    #kv[Domain shift:][train and deployment come from different sources (scanned forms → phone photos).] \
    #kv[Wasserstein / Jensen–Shannon:][distribution distances some tools use instead of p-values for large samples.]
  ]

  #gap
  #section-title([19 · Self-check])
  #card(accent: palette.green)[
    + Fraud jumps from 1 % to 5 % but the transaction features look unchanged. Which drift? What do you re-tune?
    + Train has 2 000 rows with city shares 50/30/20 %; production has 400 rows: 150/150/100. Compute the expected counts for `chisquare`.
    + Why must PSI bins come from the reference, not from production?
    + Your loan labels arrive after 90 days. Name two things you can monitor *today*.
    + 40 features tested daily at $alpha = 0.05$ with no real drift: how many false alarms per day should you expect?
    #v(2pt)
    #tiny-note[*Answers.* (1) label drift $P(Y)$; the decision threshold / review capacity. (2) $400 times (0.5, 0.3, 0.2) = (200, 120, 80)$; $chi^2 = 12.5 + 7.5 + 5 = 25$. (3) bins must be fixed and comparable across windows; production-based bins move with the drift they should measure. (4) input drift (KS/PSI/chi-squared) and prediction/confidence distributions. (5) $40 times 0.05 = 2$.]
  ]
],
)
