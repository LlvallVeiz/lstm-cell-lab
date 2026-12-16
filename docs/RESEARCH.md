# Research notes

Why this project is built the way it is, and the sources behind each
decision. Every reference below is a real, checkable publication; the
numbers in the README come only from running this repository's code.

## The problem: learning across a long time lag

A vanilla recurrent network computes `h_t = tanh(Wx x_t + Wh h_{t-1} + b)`.
Backpropagating a loss at time `T` to an input at time `t` multiplies by
`Wh` and by `tanh'(.)` (magnitude at most 1, usually much less) once per
intervening step, so the gradient typically decays or grows geometrically
with the lag `T - t`. Bengio, Simard & Frasconi (1994) analysed why this
makes gradient descent struggle to learn long-term dependencies.

The **adding problem** is the classic synthetic test of exactly this
ability, introduced with the LSTM itself (Hochreiter & Schmidhuber, 1997):
a value channel carries a fresh random number every step, a marker channel
flags two of those steps, and the network must output the sum of the two
marked values after the sequence ends. Everything unmarked is a
distractor. This repository uses a long-lag variant — first marker in the
first quarter of a `T = 40` sequence, second marker in the last quarter —
so the first marked value must survive 21–39 steps of distractors before
it can be used.

## The LSTM cell

Hochreiter & Schmidhuber (1997) introduced the memory cell with input and
output gates and an additive cell-state update,
`c_t = f_t * c_{t-1} + i_t * g_t`. When the forget gate `f_t` is near 1,
`dL/dc_{t-1} = f_t * dL/dc_t` passes the gradient back almost unchanged —
the "constant error carousel". Gers, Schmidhuber & Cummins (2000) added
the forget gate itself (the original cell could not reset its state),
which is the form implemented here: input, forget, candidate and output
gates, no peephole connections.

Two initialisation choices follow the literature:

- **Positive forget bias.** The forget-gate bias starts at 2.0, so
  `f ≈ sigmoid(2) ≈ 0.88` and the cell begins training in "remember"
  mode. Jozefowicz, Zaremba & Sutskever (2015), in their empirical study
  of recurrent architectures, found forget-bias initialisation important
  for LSTM performance.
- **Xavier/Glorot uniform weights**, bound `sqrt(6/(fan_in + fan_out))`
  (Glorot & Bengio, 2010), for both models, so neither gets a
  hand-tuned initialisation advantage.

The output bias starts at 1.0, the mean of the adding-problem target
(sum of two `U[0,1)` values), so both models start at the mean-predictor
baseline and must earn every improvement from memory, not from learning
the target's mean.

## Optimisation

- **Adam** (Kingma & Ba, 2015), implemented from the paper's update rule
  with bias correction; `beta1 = 0.9`, `beta2 = 0.999`, `eps = 1e-8`,
  learning rate 0.005.
- **Global-norm gradient clipping** at 1.0, the standard guard against
  exploding gradients in recurrent networks (Pascanu, Mikolov & Bengio,
  2013).
- **Manual BPTT, no autograd.** Gradients are derived by hand and then
  *proven* against central finite differences in the test suite
  (max relative error ~1e-8 for the LSTM, ~5e-10 for the RNN on the
  checked configuration). A gradient check that passes for every
  parameter is stronger evidence than eyeballing the derivation.

## The gradient-vs-lag diagnostic, and what it actually showed

The `diagnostic` subcommand measures `||dL/dh_{T-1-k}||` and
`||dL/dx_{T-1-k}||` versus lag `k` at initialisation, on probe sequences
of length 100 (longer than the training length, to expose asymptotic
decay). The textbook expectation is that the RNN's gradient vanishes with
lag while the LSTM's survives. At this scale that is **not** what
happens, and the README reports the measured curves rather than the
textbook story:

- The LSTM's `||dL/dh||` drops by about an order of magnitude within the
  first few lags (the final step receives gradient directly from the
  output head; earlier steps do not), then **plateaus** — normalised
  values 0.064 at lag 25, 0.075 at lag 50, 0.128 at lag 99. That floor is
  the constant error carousel doing its job.
- The RNN's `||dL/dh||` stays between 0.72 and 1.05 of its lag-0
  value out to lag 99: at hidden size 16 with Xavier initialisation the
  recurrent matrix's spectral radius is near 1 and the tanh units are not
  saturated, so the gradient magnitude does not vanish at initialisation.

So the RNN's failure to learn this task (final held-out MSE 0.088 vs the
LSTM's 0.0013, same budget) cannot be blamed on vanishing gradient
*magnitude* at initialisation. The more defensible interpretation —
labelled as interpretation, not measurement — is interference: the RNN
must store the marked value in the same tanh state that every distractor
step overwrites, and the gradient signal, while large, is not *selective*
about which past step mattered. The LSTM's gates can write once, protect
the cell, and read it out at the second marker. Measuring gradient
selectivity (marked vs unmarked steps) after training would be the
natural follow-up experiment.

## Baseline fairness

Both models share hidden size (16), output head, initialisation scheme,
data stream (identical seed, so identical batches), optimiser, clipping
and step count (800 steps × batch 32 = 25,600 sequences each). They do
**not** share parameter count: an LSTM cell has four gate blocks, so it
has 1,233 parameters to the RNN's 321 at the same hidden size. A
parameter-matched RNN (hidden ≈ 32) is the obvious stronger baseline and
is listed as a limitation/future work in the README rather than silently
assumed away. The RNN baseline is the Elman (1990) architecture.

## References

1. S. Hochreiter and J. Schmidhuber, "Long Short-Term Memory,"
   *Neural Computation*, vol. 9, no. 8, pp. 1735–1780, 1997.
   https://doi.org/10.1162/neco.1997.9.8.1735
2. F. A. Gers, J. Schmidhuber, and F. Cummins, "Learning to Forget:
   Continual Prediction with LSTM," *Neural Computation*, vol. 12,
   no. 10, pp. 2451–2471, 2000.
   https://doi.org/10.1162/089976600300015015
3. Y. Bengio, P. Simard, and P. Frasconi, "Learning Long-Term
   Dependencies with Gradient Descent Is Difficult," *IEEE Transactions
   on Neural Networks*, vol. 5, no. 2, pp. 231–239, 1994.
   https://doi.org/10.1109/72.279181
4. J. L. Elman, "Finding Structure in Time," *Cognitive Science*,
   vol. 14, no. 2, pp. 179–211, 1990.
   https://doi.org/10.1207/s15516709cog1402_1
5. M. Pascanu, T. Mikolov, and Y. Bengio, "On the Difficulty of Training
   Recurrent Neural Networks," *Proceedings of ICML*, 2013.
   https://arxiv.org/abs/1211.5063
6. D. P. Kingma and J. Ba, "Adam: A Method for Stochastic Optimization,"
   *Proceedings of ICLR*, 2015.
   https://arxiv.org/abs/1412.6980
7. X. Glorot and Y. Bengio, "Understanding the Difficulty of Training
   Deep Feedforward Neural Networks," *Proceedings of AISTATS*, 2010.
   https://proceedings.mlr.press/v9/glorot10a.html
8. R. Jozefowicz, W. Zaremba, and I. Sutskever, "An Empirical Exploration
   of Recurrent Network Architectures," *Proceedings of ICML*, 2015.
   https://arxiv.org/abs/1503.04069
