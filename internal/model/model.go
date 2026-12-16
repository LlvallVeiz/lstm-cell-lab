// Package model implements, from first principles and with no autograd, a
// long short-term memory (LSTM) cell and a vanilla (Elman) RNN baseline.
// Both share the same flat parameter layout, output head, optimiser and
// training budget so the comparison in the CLI is as fair as a small
// hand-rolled experiment can make it.
//
// Parameters live in one flat []float64 per model. That makes Adam,
// gradient clipping and finite-difference gradient checking trivially
// model-agnostic: they only ever see a parameter vector and a gradient
// vector of the same length.
package model

import (
	"math"
	"math/rand"

	"github.com/LlvallVeiz/lstm-cell-lab/internal/linalg"
)

// Sample is one sequence-regression example. X is a flat row-major
// T x InputDim matrix; Target is the scalar the model must predict from
// the final hidden state. Markers records the two marked time steps of
// the adding problem (see task.go) for display purposes.
type Sample struct {
	X       []float64
	Target  float64
	Markers [2]int
}

// Model is the interface shared by the LSTM and the RNN baseline.
type Model interface {
	// Name returns "LSTM" or "RNN".
	Name() string
	// Params returns the live flat parameter vector (mutated by Adam).
	Params() []float64
	// HiddenSize returns the number of recurrent units.
	HiddenSize() int
	// Predict runs a forward pass and returns the scalar output.
	Predict(s Sample) float64
	// LossAndGrad runs forward + manual backpropagation through time.
	// grad must have length len(Params()); it is zeroed, then filled with
	// d(MSE)/d(param) for this single sample. When wantDiag is true the
	// returned slices hold ||dL/dh_t|| and ||dL/dx_t|| for every time
	// step t (used by the gradient-vs-lag diagnostic); otherwise nil.
	LossAndGrad(s Sample, grad []float64, wantDiag bool) (loss, pred float64, dhNorms, dxNorms []float64)
}

// fillXavier fills dst with U(-limit, limit) draws, limit from Xavier init.
func fillXavier(dst []float64, fanIn, fanOut int, rng *rand.Rand) {
	limit := linalg.XavierLimit(fanIn, fanOut)
	for i := range dst {
		dst[i] = (rng.Float64()*2 - 1) * limit
	}
}

// mseLoss is the per-sample squared error and its derivative w.r.t. pred.
func mseLoss(pred, target float64) (loss, dPred float64) {
	d := pred - target
	return d * d, 2 * d
}

// zero sets every element of v to 0.
func zero(v []float64) {
	for i := range v {
		v[i] = 0
	}
}

// tanh is math.Tanh, named for readability in the cell equations.
func tanh(x float64) float64 { return math.Tanh(x) }
