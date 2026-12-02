# CineMAS: Statistical Methods and Measurement Supplement

Version reference. This supplement supports the scoring, statistical analysis, and rating procedures described in the manuscript. Only aggregate results are shared. Individual responses, initial ratings, allocation identifiers, and administrative records are excluded.

## S1. Knowledge testing, SUS, and analysis units

Thirty students contributed complete analyzed records, with 15 in the CineMAS condition and 15 in the control condition. The knowledge pre-test preceded the system introduction and intervention. The recorded test was K-01, administered in the same form at pre- and post-test. It comprises eight multiple-choice items (two points each) and four short-answer items (six points each). The content domains are production-stage sequencing, character and visual continuity, shot planning, and prompt revision.

Knowledge scores are converted using $100 \times \mathrm{raw}/40$. Gain is the student's post-test minus pre-test score. Short-answer scores entered in the study records are retained; no retrospective rescoring was undertaken for the reported analysis. All analyzed records are complete; there are no outcome-based student exclusions or imputed scores.

SUS responses remain on their original 1–5 response scale. For response $r_j$, item contribution is $r_j-1$ for odd-numbered items and $5-r_j$ for even-numbered items. The sum of the ten contributions is multiplied by 2.500. The resulting 0–100 score is neither a satisfaction percentage nor a learning score. Missing responses must not be silently replaced by midpoint responses.

The independent analysis unit is the student. For each of four artifact dimensions, the student's score is the arithmetic mean of three experts' independent initial integer ratings, not a consensus replacement. Multiple ratings and dimensions do not increase the student sample size.

The archived instrument reference files retain their original version labels. The provided blank reference form is v1.1, whereas the analyzed records identify K-01 v1.0. The reference form documents content and scoring; it is not relabeled as the historical administered version. Instrument-version reconciliation is distinct from recomputation of the already recorded scores.

## S2. Between-group tests and uncertainty

Two-sided Mann–Whitney tests assign ties their midranks. Exact conditional probabilities enumerate the label-permutation distribution while fixing both group sizes and retaining the observed tie structure. Integer dynamic programming doubles midranks and weights each tied-rank allocation by its binomial multiplicity. The probability is twice the smaller inclusive tail probability, capped at one.

The reported $U$ is for CineMAS; the control statistic is $225-U$. Cliff's effect size is

$$
\delta=P(X_{\mathrm{CineMAS}}>X_{\mathrm{Control}})-P(X_{\mathrm{CineMAS}}<X_{\mathrm{Control}}).
$$

It also equals $2U/(15\times15)-1$. Positive values favor CineMAS. The test assumes independent students and exchangeable group labels under the null; exact computation is not a separate justification for the allocation mechanism.

Mean differences and $\delta$ have pointwise 95% BCa bootstrap intervals from 50,000 student-level resamples independently within each group (seed 20260909). All effects, including those whose intervals include zero, are reported. These are not simultaneous confidence intervals. The seven-outcome Holm family comprises post-test, gain, SUS, and four artifact dimensions. Pre-test is baseline information outside that family. Baseline adjustment is not selected by testing the pre-test.

The exploratory ANCOVA is

$$
\mathrm{post}_i=\beta_0+\beta_1 I(\mathrm{CineMAS}_i)+\beta_2(\mathrm{pre}_i-\overline{\mathrm{pre}})+\varepsilon_i.
$$

It uses HC3 robust covariance and a Student t reference distribution with 27 residual degrees of freedom. The pooled pre-test mean is 59.500. The model assumes independent students, a linear baseline relation and a common baseline slope. Its pointwise interval is a sensitivity result outside the Holm family, not a replacement for the primary nonparametric analysis. The figure displays the adjusted contrast and its interval without individual records.

Full-precision aggregates are supplied in CSV and JSON. Manuscript-facing tables and labels round to three decimal places; small probabilities retain scientific notation.

## S3. Three-expert ordinal agreement

All three experts independently rated each of 30 student artifacts on four 1–5 dimensions. For each dimension, the three expert pairs contribute 30 paired observations each. Agreement uses the initial integer categories, not the averaged artifact scores used in the between-group comparison.

Linear-weighted Cohen's kappa is appropriate for an explicitly identified pair of raters on ordered categories. It distinguishes adjacent from more distant disagreement while preserving the complete five-category scale; it is not a single three-rater coefficient. With observed proportions $p_{ij}$ and marginal proportions $p_{i+}$ and $p_{+j}$,

$$
w_{ij}=1-\frac{|i-j|}{4},\quad
P_o=\sum_{i,j}w_{ij}p_{ij},\quad
P_e=\sum_{i,j}w_{ij}p_{i+}p_{+j},\quad
\kappa_w=\frac{P_o-P_e}{1-P_e}.
$$

Each 5-by-5 contingency table retains categories 1–5 even when a category has zero observations. All four dimensions and all three ratings travel together when resampling a student. The 50,000 BCa resamples are stratified by the two groups, with a group-weight-preserving delete-one jackknife and seed 20260909. Inference conditions on the fixed expert panel.

The supplementary overall coefficient is ordinal Krippendorff alpha, $\alpha=1-D_o/D_e$. Coincidence counts use units with at least two observed ratings; ordinal distances are squared distances between cumulative marginal-frequency midpoints. Frequencies and distances are recalculated in resamples. This chance model differs from pairwise kappa, so the coefficients are reported together rather than choosing the more favorable value.

Initial scoring and later consensus are separate. Initial ratings are retained before discussion; consensus records identify the artifact, dimension, participating experts, original categories, discussion, and explicitly agreed category. An arithmetic mean rounded to an integer is not a consensus procedure. Consensus does not replace initial ratings in agreement or group analyses.

## S4. Ten-expert technical-rating workflow

The technical panel comprises four screenwriters, three directors, two film professors, and one visual-effects artist. Rubric familiarization and practice calibration are distinct from formal assessment. Formal outputs have blinded system identifiers; experts rate their assigned subsets independently using integer categories. Assignment, presentation order, completion, and any subsequent discussion are recorded separately.

The unit is a story–system output. Ratings of the same output are paired; outputs derived from the same story form a cluster. An unassigned expert–output combination is missing by design, not a zero. Pairwise agreement requires reporting the actual overlap between the relevant experts.

The archived agreement diagnostic covers 12 outputs, three source stories, four system codes, 40 expert–output records, and three or four ratings per output. The technical coefficients in the aggregate file describe this subset. They are not estimates for the full 150-output design. With only three source-story clusters, leave-one-story diagnostics are descriptive sensitivity checks, not well-supported inferential confidence intervals for the full experiment.

## S5. Internal consistency and measurement interpretation

K-01 was developed around the instructional tasks and relevant literature; content alignment supports relevance to those tasks, not independent validation as a general ability scale. The Chinese SUS working wording follows the ten-item polarity structure of Brooke's instrument. Evidence about the original SUS is not automatically evidence about this wording or sample.

Raw Cronbach alpha is computed on knowledge item scores and correctly keyed SUS item contributions:

$$
\alpha=\frac{k}{k-1}\left(1-\frac{\sum_{j=1}^{k}s_j^2}{s_{\mathrm{total}}^2}\right).
$$

| Instrument | CineMAS | Control | Pooled |
| --- | --- | --- | --- |
| Knowledge pre-test | 0.754 | 0.824 | 0.791 |
| Knowledge post-test | 0.783 | 0.799 | 0.808 |
| SUS | −8.889 | 0.943 | 0.907 |

The negative CineMAS SUS coefficient reflects negative mean keyed inter-item covariance and restricted total-score variation. It is retained rather than corrected by changing responses. Pooled consistency does not establish consistency within either group. Accordingly, the SUS comparison concerns observed totals, and all diagnostics are exploratory rather than evidence of structural validity.

## S6. Written reflections and codebook

Thirty participants provided written reflections. The three prompts concern (1) how the workflow shaped understanding of filmmaking stages, (2) the most difficult stage and why, and (3) how feedback or prompt revision affected creative decisions. Two researchers independently coded responses inductively, compared initial codes, discussed disagreements, and organized the resulting themes.

The accompanying thematic codebook organizes four themes already reported in the manuscript: workflow visibility, targeted feedback, narrative–visual connections, and difficulty controlling fine-grained video details. It provides operational inclusion and exclusion rules without participant quotations or fabricated frequencies. It is the current documentation of the themes, not a substitute for the original coding audit trail. Disagreement, mixed experiences, and negative cases should be retained in the internal record rather than forced into a favorable theme.

A coding unit is a meaning-bearing segment within one response. Several segments or codes can belong to the same student; they are not independent participants. Researcher consensus concerns code interpretation, not agreement among participants or a measure of the prevalence of a learning mechanism.

## S7. Ethics, access, and reproducibility

The study was approved by the Beijing Normal University ethics review committee (approval no. BNU202504100016).

We thank the reviewers for their rigorous attention to transparency. The shared package excludes individual responses, expert initial-score matrices, and identifying administrative records. According to the authors, the full collection also contains material connected to other ongoing, unpublished projects; unrestricted release could disclose that work before publication. We provide aggregate estimates, methodological details, codebooks, and reusable code as the current alternative.

The code and aggregate files support calculation inspection and repeat analyses with authorized inputs. Access to the underlying study records remains necessary to reproduce participant-level estimates. A public GitHub release is planned subject to release review; this package does not assert an existing public repository.

The PPO appendix is a source-only extraction with original provenance documentation. Its numerical tests inspect the implementation. No generated demonstration dataset, learned checkpoint, or training curve is represented as an empirical record of the evaluated system.

## S8. Student aggregate results

| Outcome | CineMAS mean ± SD | Control mean ± SD |
| --- | --- | --- |
| Pre-test | 58.667 ± 15.262 | 60.333 ± 19.545 |
| Post-test | 88.333 ± 11.127 | 74.667 ± 15.892 |
| Knowledge gain | 29.667 ± 6.399 | 14.333 ± 5.384 |
| SUS | 86.333 ± 1.291 | 67.000 ± 11.960 |
| Narrative coherence | 4.156 ± 0.547 | 2.867 ± 0.676 |
| Character consistency | 3.733 ± 0.704 | 2.667 ± 0.756 |
| Visual quality | 3.600 ± 0.704 | 3.200 ± 0.640 |
| Overall creativity | 3.400 ± 0.704 | 2.467 ± 0.862 |

Both groups have 15 students. The next table reports the CineMAS U statistic; exact p values retain the tie structure. Holm correction excludes the pre-test.

| Outcome | U | Exact p | Holm p | Cliff's delta [95% CI] |
| --- | --- | --- | --- | --- |
| Pre-test | 115.500 | 0.910 | — | 0.027 [-0.413, 0.462] |
| Post-test | 167.500 | 0.021 | 0.042 | 0.489 [0.062, 0.778] |
| Knowledge gain | 219.000 | 3.739e-07 | 2.617e-06 | 0.947 [0.711, 1.000] |
| SUS | 203.000 | 7.620e-06 | 4.572e-05 | 0.804 [0.400, 1.000] |
| Narrative coherence | 205.000 | 1.659e-05 | 8.297e-05 | 0.822 [0.609, 0.938] |
| Character consistency | 186.500 | 0.001 | 0.005 | 0.658 [0.316, 0.858] |
| Visual quality | 147.500 | 0.155 | 0.155 | 0.311 [-0.080, 0.631] |
| Overall creativity | 175.000 | 0.007 | 0.020 | 0.556 [0.173, 0.804] |

| Outcome | Mean difference | 95% BCa CI |
| --- | --- | --- |
| Pre-test | -1.667 | [-14.667, 9.500] |
| Post-test | 13.667 | [3.833, 22.667] |
| Knowledge gain | 15.333 | [11.333, 19.667] |
| SUS | 19.333 | [14.000, 25.667] |
| Narrative coherence | 1.289 | [0.889, 1.733] |
| Character consistency | 1.067 | [0.600, 1.600] |
| Visual quality | 0.400 | [-0.133, 0.800] |
| Overall creativity | 0.933 | [0.400, 1.533] |

Intervals are pointwise, not simultaneous; effect direction is CineMAS minus control.

## S9. Aggregate agreement results

| Dimension | Pair / coefficient | Estimate | 95% BCa CI |
| --- | --- | --- | --- |
| Narrative coherence | E01-E02 | 0.384 | [0.173, 0.592] |
| Narrative coherence | E01-E03 | 0.390 | [0.177, 0.574] |
| Narrative coherence | E02-E03 | 0.448 | [0.255, 0.605] |
| Narrative coherence | all_three | 0.664 | [0.500, 0.782] |
| Character consistency | E01-E02 | 0.378 | [0.196, 0.519] |
| Character consistency | E01-E03 | 0.330 | [0.127, 0.519] |
| Character consistency | E02-E03 | 0.472 | [0.269, 0.637] |
| Character consistency | all_three | 0.665 | [0.526, 0.781] |
| Visual quality | E01-E02 | 0.206 | [0.013, 0.371] |
| Visual quality | E01-E03 | 0.206 | [0.011, 0.373] |
| Visual quality | E02-E03 | 0.333 | [0.067, 0.557] |
| Visual quality | all_three | 0.513 | [0.372, 0.656] |
| Overall creativity | E01-E02 | 0.336 | [0.154, 0.502] |
| Overall creativity | E01-E03 | 0.390 | [0.232, 0.547] |
| Overall creativity | E02-E03 | 0.476 | [0.294, 0.636] |
| Overall creativity | all_three | 0.683 | [0.568, 0.782] |

Each coefficient concerns 30 artifacts. The all_three rows report ordinal Krippendorff alpha, not a three-rater Cohen coefficient.

| Technical dimension | Ordinal alpha (12-output subset) |
| --- | --- |
| Theme consistency | 0.775 |
| Character development | 0.563 |
| Plot coherence | 0.483 |
| Creativity | 0.754 |

These subset coefficients are descriptive; see S4 for sample and dependence structure.
