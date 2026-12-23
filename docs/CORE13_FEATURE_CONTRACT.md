# Exact Core13 causal feature contract

Let `L_t` be the backbone's cumulative class-support vector after observing prefix `1..t`, with `t` one-based and `T` the fixed global maximum number of bins. Core13 never uses a sample's future endpoint to normalize a current feature. Endpoint lengths are used only to mask unobserved suffix positions during offline evaluation.

Define the causal step support

`D_1 = L_1`, and `D_t = t L_t - (t-1) L_(t-1)` for `t > 1`.

For any class-support vector `z`, let `p = softmax(z)`, `z_(1) >= z_(2)` be the largest two logits, `p_(1) >= p_(2)` the largest two probabilities, `mu(z)` its class mean, and `sigma(z) = max(std(z), 1e-6)`. The seven output statistics are:

1. `MSP(z) = p_(1)`
2. `PMargin(z) = p_(1) - p_(2)`
3. `EntropyConfidence(z) = 1 + sum_c p_c log(p_c) / log(C)`
4. `NormalizedLogitMargin(z) = (z_(1) - z_(2)) / sigma(z)`
5. `LogitStd(z) = std(z)`
6. `Top1Z(z) = (z_(1) - mu(z)) / sigma(z)`
7. `Concentration(z) = sum_c p_c^2`

Let `w_t = argmax_c L_(t,c)` be the cumulative winner. The 13 inputs, in model order, are:

1. `t / T`
2. `log(1+t) / log(1+T)`
3--9. the seven statistics above evaluated on `L_t`
10. `1[argmax_c D_(t,c) = w_t]`
11. signed current-step support for the cumulative winner,
   `(D_(t,w_t) - max_(c != w_t) D_(t,c)) / sigma(D_t)`
12. `MSP(D_t) - MSP(L_t)`
13. `PMargin(D_t) - PMargin(L_t)`

The physical controller is `Linear(13,24) -> ReLU -> Linear(24,12) -> ReLU -> Linear(12,1)`, totaling 649 trainable parameters and 612 dense MACs per scored prefix.

The training label at a legal prefix is `1[current prediction is wrong AND Natural-Full prediction is correct]`. The scalar sigmoid output is therefore an empirical harmful-revision score. It is not asserted to be a calibrated probability or a distribution-free risk bound.

At runtime, a release requires two consecutive scores at or below the frozen threshold and the same predicted winner in both prefixes. If no release is authorized, execution reaches the sample's natural endpoint. Suffix mutation tests in the reference runner verify that modifying only future inputs leaves all earlier Core13 features unchanged.
