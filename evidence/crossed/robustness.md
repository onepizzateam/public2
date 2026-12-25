# Sensitivity to speaker, encoder and duration

These descriptive checks reuse the locked outcomes. The percentile interval resamples whole speakers with both outcomes together (20,000 draws, seed 4781). It treats the two scripts and generated targets as fixed. It does not quantify uncertainty across scripts.

- Primary correlation 0.370, 95% speaker bootstrap interval [-0.102, 0.739]
- Leave-one-speaker-out range [0.199, 0.486]
- Correlation after removing linear dependence on C minus D read duration 0.478

## Cross-encoder correlations

Rows use target 1 and the first real anchor. Columns use target 2 and the second anchor. Each cell correlates C minus D similarity contrasts across speakers.

| Encoder | ERes | CAM | ResNet |
|---|---:|---:|---:|
| ERes | 0.276 | 0.188 | 0.302 |
| CAM | 0.277 | 0.295 | 0.133 |
| ResNet | 0.451 | 0.293 | 0.426 |

## Speaker allocation versus a fixed script

The better fixed script is chosen in hindsight on target 2. The oracle also sees target 2. Their difference is the largest mean improvement any allocation could achieve on that target.

- Best fixed similarity 0.4408
- Maximum allocation improvement 0.0268
- Target 2 speakers favoring C 12/18

Even a repeatable contrast may come from a better individual take. Separating take quality from script suitability requires independent recordings of the same lines by the same people.

## Exploratory removal of the population average

Added after the kernel chose the same line for everyone. The residual rule uses only the sign of the individual prediction minus its training-fold mean. The comparison distributes the same expected number of C requests randomly. This isolates assignment from overall script frequency. It is a diagnostic on already inspected data.

C chosen for 8/18 speakers. Assignment gain +0.00057.

| Rule | Similarity | Zipformer WER | Read seconds |
|---|---:|---:|---:|
| Residual | 0.4303 | 12.04% | 3.62 |
| Same mix at random | 0.4297 | 10.19% | 3.66 |
