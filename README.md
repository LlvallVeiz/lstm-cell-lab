# LSTM Cell Lab — Long Short-Term Memory from Scratch in Go

![preview](assets/preview.png)

Built by [Muhammad Rivaldy Pratama](https://github.com/LlvallVeiz) (LlvallVeiz).

A complete LSTM (long short-term memory) network implemented from first
principles in pure Go — hand-rolled matrix ops, manual backpropagation
through time with no autograd, Adam, gradient clipping — trained on the
classic **long-lag adding problem** and compared head-to-head against a
vanilla RNN baseline under an identical training budget. The LSTM learns
to carry a marked value across up to 39 distractor steps and reaches a
held-out MSE of **0.001334**; the RNN, given the same data, optimiser and
step count, stalls at **0.087971** — 65.9× higher. A gradient-norm-vs-lag
diagnostic is included, and it shows something more interesting than the
textbook story (see below). Every number in this README comes from a real
seeded run of the code in this repo and reproduces exactly.

## The task

Each sequence has `T = 40` steps and two input channels:

- **Value channel:** a fresh `U[0,1)` number every step.
- **Marker channel:** 0 everywhere except at two marked steps.

The first marker falls in steps `[0, 10)`, the second in `[30, 40)`. The
target, read out after the final step, is the **sum of the two marked
values**. The first marked value must be remembered across 21–39 steps of
distractor values before the second marker arrives — exactly the
long-range-memory ability LSTMs were invented for
(Hochreiter & Schmidhuber, 1997). Always predicting the target mean (1.0)
scores MSE 0.160434 on the held-out set; that is the no-memory baseline
both models must beat.

## Results (real run, deterministic seeds)

Configuration: hidden size 16 for both models, batch 32, 800 optimiser
steps (25,600 training sequences per model, generated on the fly so no
batch repeats), Adam lr 0.005, global-norm gradient clipping at 1.0,
Xavier-uniform initialisation, evaluation on 1,000 held-out sequences.
Both models see the identical data stream (same seed); only the cell
differs.

| Model | Parameters | Initial eval MSE | Final eval MSE | Final RMSE |
|-------|-----------:|-----------------:|---------------:|-----------:|
| LSTM  | 1,233 | 0.229038 | **0.001334** | 0.0365 |
| Vanilla RNN | 321 | 0.546187 | 0.087971 | 0.2966 |
| Mean predictor (no memory) | — | — | 0.160434 | 0.4005 |

The LSTM's final MSE is 65.9× lower than the RNN's and 120× lower than
the mean-predictor baseline. The RNN does learn something (45% below the
baseline MSE — it can use the second, recent marker), but it cannot
reliably retain the first marked value. Note the parameter asymmetry,
stated openly: at the same hidden size an LSTM has four gate blocks, so
it has ~3.8× the RNN's parameters. A parameter-matched RNN is listed
under Limitations.

Held-out MSE during training (from `examples/output.txt`):

```
step               LSTM            RNN
0              0.229038       0.546187
100            0.156922       0.165264
200            0.118583       0.158898
300            0.026817       0.160307
400            0.007518       0.162712
500            0.004267       0.146468
600            0.002948       0.141396
700            0.003028       0.097482
800            0.001334       0.087971
```

First five held-out examples after training:

```
markers          target       LSTM        RNN
[5   37    ]     1.0287     1.0486     0.7755
[4   31    ]     0.9866     0.9956     0.6449
[5   39    ]     1.1925     1.1243     1.2180
[8   32    ]     0.9942     0.9923     1.2900
[1   34    ]     0.4369     0.4788     0.9285
```

## Gradient-flow diagnostic: an honest surprise

`lstm diagnostic` measures `||dL/dh||` and `||dL/dx||` versus lag at
initialisation (probe sequences of length 100, mean of 128 samples,
normalised to lag 0):

```
lag       LSTM ||dh||     RNN ||dh||    LSTM ||dx||     RNN ||dx||
0            1.000000       1.000000       1.000000       1.000000
5            0.087220       0.750833       1.047058       0.556272
10           0.078688       0.783032       0.910842       0.564358
25           0.063862       0.953864       0.444846       0.729450
50           0.074771       0.803409       0.222771       0.635435
75           0.080416       0.872186       0.263806       0.656989
99           0.127682       1.054053       0.204200       1.311069
```

The LSTM's hidden-state gradient drops about an order of magnitude in the
first few lags, then **plateaus** (0.064–0.128 from lag 25 to 99) — the
constant error carousel. But the RNN's gradient does **not** vanish at
initialisation at this scale: it stays between 0.72 and 1.05 of its lag-0
value out to lag 99 (Xavier init at hidden 16 puts the recurrent spectral
radius near 1, and the tanh units start unsaturated). So the RNN's
training failure here is not explained by vanishing gradient magnitude at
init; the likelier mechanism is interference — the marked value must live
in the same tanh state that every distractor overwrites, while the LSTM's
gates write once and protect the cell. That mechanism is an
interpretation, not a measurement; `docs/RESEARCH.md` discusses it and
the follow-up experiment that would test it.

## Features

- **Full LSTM cell** — input/forget/output gates, candidate, additive
  cell state; equations documented in `internal/model/lstm.go`.
- **Vanilla Elman RNN baseline** sharing the same interface, output head,
  initialisation scheme and training loop.
- **Manual BPTT, no autograd** — gradients derived by hand and proven
  against central finite differences (see `gradcheck` below).
- **Adam optimiser** from the paper's update rule, with bias correction.
- **Global-norm gradient clipping** (Pascanu et al., 2013).
- **Positive forget-gate bias** (2.0) so the cell starts in "remember"
  mode; Xavier-uniform weights; output bias initialised to the target
  mean.
- **Flat parameter vectors** — Adam, clipping and gradient checking are
  model-agnostic operations on `[]float64`.
- **Gradient-vs-lag diagnostic** for both models at initialisation.
- **Deterministic everything** — fixed seeds for init, data stream and
  evaluation set; `examples/results.json` contains no timestamps and
  reproduces byte-for-byte.
- **Standard library only.** No external Go dependencies.

## Quick start

Requires Go 1.23+.

```bash
# Train both models and compare (writes examples/results.json)
go run ./cmd/lstm train -out examples/results.json

# Verify manual BPTT against finite differences
go run ./cmd/lstm gradcheck

# Gate-activation trace of an untrained LSTM on one sequence
go run ./cmd/lstm demo

# Gradient-norm-vs-lag diagnostic at initialisation
go run ./cmd/lstm diagnostic

# Tests
go test ./...
```

`train` accepts `-steps`, `-batch`, `-hidden`, `-length`, `-lr` and
`-out` flags; the defaults are the configuration behind the numbers
above. Full output of the default run is in
[`examples/output.txt`](examples/output.txt), and the machine-readable
results (training history, diagnostic curves, example predictions) in
[`examples/results.json`](examples/results.json). The preview image is
generated from that JSON:

```bash
python3 tools/make_preview.py   # requires matplotlib
```

Gradient check output (real run):

```
Finite-difference gradient check (central differences, eps=1e-5, hidden=4, T=6)
LSTM: 117 params, max relative error 1.008e-08
RNN:  33 params, max relative error 4.644e-10
```

## How it works

Per time step, with input `x_t`, previous hidden state `h_{t-1}` and
previous cell state `c_{t-1}`:

```
i_t = sigmoid(Wx_i x_t + Wh_i h_{t-1} + b_i)   input gate
f_t = sigmoid(Wx_f x_t + Wh_f h_{t-1} + b_f)   forget gate
g_t = tanh   (Wx_g x_t + Wh_g h_{t-1} + b_g)   candidate
o_t = sigmoid(Wx_o x_t + Wh_o h_{t-1} + b_o)   output gate
c_t = f_t * c_{t-1} + i_t * g_t                cell state (additive)
h_t = o_t * tanh(c_t)                          hidden state
y   = Wy . h_T + by                            scalar prediction
```

The additive cell update is the whole point: when `f_t ≈ 1`, the gradient
`dL/dc_{t-1} = f_t * dL/dc_t` flows backward almost unchanged. The RNN
baseline (`h_t = tanh(Wx x_t + Wh h_{t-1} + b)`) has no such protected
path. Backpropagation through time is unrolled by hand for both cells in
`internal/model/`, accumulating weight gradients as outer products over
time steps.

## Project structure

```
cmd/lstm/main.go            CLI: train / demo / gradcheck / diagnostic
internal/linalg/            flat-slice vector/matrix ops (+ tests)
internal/model/
  model.go                  shared Model interface, Sample type
  lstm.go                   LSTM cell: forward, manual BPTT, gate trace
  rnn.go                    vanilla RNN baseline: forward, manual BPTT
  optim.go                  Adam + global-norm gradient clipping
  task.go                   long-lag adding problem, evaluation, baseline
  train.go                  training loop + gradient-lag diagnostic
  gradcheck.go              central finite-difference gradient checking
  model_test.go             gradient checks, init, gates, Adam, clipping
  train_test.go             task structure, determinism, learning smoke test
docs/RESEARCH.md            design rationale + references
examples/output.txt         full stdout of the default training run
examples/results.json       machine-readable results of that run
tools/make_preview.py       regenerates assets/preview.png from the JSON
assets/preview.png          training curves + gradient diagnostic
```

## Design decisions

- **Same budget, same data, same head.** Both models get identical
  batches (same data-stream seed), optimiser, clipping, step count and
  evaluation set, so the cell is the only difference. Parameter count is
  *not* matched (see Limitations) and is reported, not hidden.
- **On-the-fly training data.** Sequences are generated per batch from a
  seeded stream; the model never sees a batch twice, so the held-out MSE
  measures generalisation of the memory skill, not memorisation.
- **Output bias = target mean.** Both models start at the mean-predictor
  baseline; every improvement must come from actually remembering.
- **Forget bias 2.0.** Starts the cell remembering (`f ≈ 0.88`);
  `demo` shows the untrained gate activations.
- **Diagnostic at initialisation, probe T=100.** Measuring before
  training isolates gradient flow from final-loss magnitude; the longer
  probe exposes asymptotic decay that `T=40` would hide.
- **Gradient check as a first-class command and test.** Hand-derived BPTT
  is only trustworthy once finite differences agree for every parameter.
- **No timestamps in results JSON.** Re-running `train` reproduces
  `examples/results.json` exactly, so the preview and README numbers can
  always be re-verified.

## Limitations

- **Parameter count is not matched** (LSTM 1,233 vs RNN 321 at hidden
  16). A parameter-matched RNN (hidden ≈ 32) would be a stronger
  baseline; the current comparison answers "same hidden size and budget",
  not "same parameter count".
- **Single seed, single configuration.** Results are exact for the
  stated seeds but no seed sweep or hyperparameter search was run; the
  LSTM's last-step MSE (0.001334, down from 0.003418 at step 750) shows
  run-to-run jitter exists at this scale.
- **Synthetic task only.** The adding problem isolates long-range memory;
  it says nothing about language, forecasting or other sequence tasks.
- **Single layer, no peepholes, scalar output, full BPTT.** No stacking,
  dropout, truncated BPTT or sequence-to-sequence decoding.
- **CPU, single-threaded, unbatched math.** Correctness and clarity over
  speed; the default training run is a small experiment, not a benchmark.
- **Diagnostic interpretation.** The interference explanation for the
  RNN's failure is a hypothesis consistent with the measurements, not a
  measured fact (see `docs/RESEARCH.md`).

## Tests

22 tests, all passing (`go test ./...`), covering: finite-difference
gradient checks for both cells, parameter counts, forget/output bias
initialisation, gate activation ranges, deterministic init and training,
adding-problem structure (marker placement, target sum), mean-baseline
statistics, Adam bias correction, gradient clipping, a short-training
learning smoke test, and diagnostic shapes. `go vet` and `gofmt` are
clean.

## Skills demonstrated

Go (standard library only) · recurrent neural networks · LSTM gates and
cell state · backpropagation through time derived by hand · Adam ·
gradient clipping · finite-difference gradient checking · Xavier
initialisation · controlled baseline comparison · gradient-flow
diagnostics · deterministic experiment design · data visualisation from
program output (matplotlib)

## References

Hochreiter & Schmidhuber (1997), Gers et al. (2000), Bengio et al.
(1994), Elman (1990), Pascanu et al. (2013), Kingma & Ba (2015), Glorot &
Bengio (2010), Jozefowicz et al. (2015) — full citations, URLs and how
each source shaped the design are in
[`docs/RESEARCH.md`](docs/RESEARCH.md).

## License

MIT — see [LICENSE](LICENSE).
