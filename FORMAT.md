# Scoring contract

Each submission row has exactly two keys, an opaque string `id` and `scores`. The evaluator reads a separate reference table with `id`, `axis`, `panel`, `field`, `unit`, `group` and the metric-specific fields below. Here `unit` is one recording or simulated start, and `group` is the outer source group. Scores are joined by identity. Extra predictions, missing IDs, duplicate keys, bad shapes, nonfinite values and invalid outcomes fail validation.

| Axis | Expected scores | Reference fields | Readout |
|---|---|---|---|
| A, B, C, E | Two rows for the conditions, two columns for the same two options. Higher wins. | `correct` is a permutation of [0, 1]. `epsilon` is the native tolerance. | Paired success, both wrong, fixed option, ties, average single accuracy and signed response |
| D | Two cosines in order, direct prediction then recursive feedback | `epsilon` | Feedback minus direct, worse fraction and tie fraction |
| F | One event probability, inclusive of 0 and 1 | `outcome` is 0 or 1 | Brier score and event rate |

For a distance, negate each score before submission. A tie contributes no correct choice. The signed response is positive only when the sum of the two correct-minus-wrong margins exceeds the tolerance. Answers are never forced to be different. Conditions and options may be independently permuted, as long as the two condition rows keep a common option order.

For A–E the point estimates average trials within the unit before averaging units within a field. For F they average events within each source group, then groups. There is no cross-panel or cross-model total. Some project analyses have additional eligibility rules or distinct units. This small interface covers the selected scalar comparisons. Refer to the corresponding panel protocol for training, controls, masks, ties and uncertainty estimates.


The Rails archive includes the answer key. The local evaluator converts it to reference rows and passes only frame arrays to the prediction callback. This trusted-process interface does not protect labels against untrusted code.
