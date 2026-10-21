# Verified results

CNN checkpoint selected by validation loss; official MNIST test evaluated after selection.

| Metric | Value |
|---|---:|
| test_accuracy | 0.9823 |
| precision_macro | 0.9823 |
| recall_macro | 0.9822 |
| f1_macro | 0.9822 |
| test_loss | 0.0504 |

Errors: 177 / 10,000 test images. Selected epoch: 5.

Training/validation sizes: 50,000 / 10,000. Seed: 42.

These results cover the official MNIST digit benchmark, not letters, words or general photographs. The CLI uses foreground cropping and centering for custom images; this transform is not part of the benchmark test. Probabilities are not calibrated.

Independent checks: checksum, split isolation/coverage, saved-model replay, probability normalization, metric agreement, image prediction, blank rejection.
