package model

import (
	"math"
	"math/rand"
	"testing"
)

// The finite-difference checks are the core correctness proof: manual
// BPTT must match numerical gradients for every parameter.
func TestLSTMGradientCheck(t *testing.T) {
	m := NewLSTM(InputDim, 4, rand.New(rand.NewSource(42)))
	s := Dataset(1, 6, 11)[0]
	if err := GradCheck(m, s, 1e-5); err > 1e-6 {
		t.Errorf("LSTM max relative gradient error = %.3e, want < 1e-6", err)
	}
}

func TestRNNGradientCheck(t *testing.T) {
	m := NewRNN(InputDim, 4, rand.New(rand.NewSource(42)))
	s := Dataset(1, 6, 11)[0]
	if err := GradCheck(m, s, 1e-5); err > 1e-6 {
		t.Errorf("RNN max relative gradient error = %.3e, want < 1e-6", err)
	}
}

func TestParameterCounts(t *testing.T) {
	lstm := NewLSTM(2, 16, rand.New(rand.NewSource(1)))
	// Wx 64x2 + Wh 64x16 + b 64 + Wy 16 + by 1
	if got, want := len(lstm.Params()), 128+1024+64+16+1; got != want {
		t.Errorf("LSTM params = %d, want %d", got, want)
	}
	rnn := NewRNN(2, 16, rand.New(rand.NewSource(1)))
	// Wx 16x2 + Wh 16x16 + b 16 + Wy 16 + by 1
	if got, want := len(rnn.Params()), 32+256+16+16+1; got != want {
		t.Errorf("RNN params = %d, want %d", got, want)
	}
}

func TestForgetBiasAndOutputBiasInit(t *testing.T) {
	m := NewLSTM(InputDim, 8, rand.New(rand.NewSource(3)))
	b := m.bias()
	for j := 0; j < 8; j++ {
		if b[8+j] != ForgetBias {
			t.Errorf("forget bias[%d] = %v, want %v", j, b[8+j], ForgetBias)
		}
		if b[j] != 0 || b[16+j] != 0 || b[24+j] != 0 {
			t.Errorf("non-forget biases must start at 0, unit %d", j)
		}
	}
	if got := m.P[len(m.P)-1]; got != 1.0 {
		t.Errorf("LSTM output bias = %v, want target mean 1.0", got)
	}
	r := NewRNN(InputDim, 8, rand.New(rand.NewSource(3)))
	if got := r.P[len(r.P)-1]; got != 1.0 {
		t.Errorf("RNN output bias = %v, want target mean 1.0", got)
	}
}

func TestGateTraceRangesAndForgetStartsOpen(t *testing.T) {
	m := NewLSTM(InputDim, 16, rand.New(rand.NewSource(42)))
	s := Dataset(1, 40, 7)[0]
	trace := m.GateTrace(s)
	if len(trace) != 40 {
		t.Fatalf("GateTrace length = %d, want 40", len(trace))
	}
	for step, g := range trace {
		for name, v := range map[string]float64{"i": g.I, "f": g.F, "o": g.O} {
			if v <= 0 || v >= 1 {
				t.Errorf("step %d gate %s mean = %v, want in (0,1)", step, name, v)
			}
		}
		if g.G <= -1 || g.G >= 1 {
			t.Errorf("step %d candidate mean = %v, want in (-1,1)", step, g.G)
		}
		if g.F < 0.8 {
			t.Errorf("step %d mean forget gate = %v, want > 0.8 at init (bias %.1f)",
				step, g.F, ForgetBias)
		}
	}
}

func TestDeterministicInitAndPredict(t *testing.T) {
	s := Dataset(1, 40, 5)[0]
	a := NewLSTM(InputDim, 16, rand.New(rand.NewSource(42)))
	b := NewLSTM(InputDim, 16, rand.New(rand.NewSource(42)))
	if a.Predict(s) != b.Predict(s) {
		t.Error("same seed must give identical LSTM predictions")
	}
	c := NewLSTM(InputDim, 16, rand.New(rand.NewSource(43)))
	if a.Predict(s) == c.Predict(s) {
		t.Error("different seeds should give different predictions")
	}
}

func TestLossAndGradDiagnosticShapes(t *testing.T) {
	for _, m := range []Model{
		NewLSTM(InputDim, 8, rand.New(rand.NewSource(42))),
		NewRNN(InputDim, 8, rand.New(rand.NewSource(42))),
	} {
		s := Dataset(1, 25, 9)[0]
		grad := make([]float64, len(m.Params()))
		loss, pred, dh, dx := m.LossAndGrad(s, grad, true)
		if want := (pred - s.Target) * (pred - s.Target); math.Abs(loss-want) > 1e-12 {
			t.Errorf("%s loss = %v, want MSE %v", m.Name(), loss, want)
		}
		if len(dh) != 25 || len(dx) != 25 {
			t.Errorf("%s diag lengths dh=%d dx=%d, want 25/25", m.Name(), len(dh), len(dx))
		}
		for i, v := range append(dh, dx...) {
			if v < 0 || math.IsNaN(v) || math.IsInf(v, 0) {
				t.Errorf("%s diag[%d] = %v, want finite and >= 0", m.Name(), i, v)
			}
		}
		_, _, dh2, dx2 := m.LossAndGrad(s, grad, false)
		if dh2 != nil || dx2 != nil {
			t.Errorf("%s diag must be nil when not requested", m.Name())
		}
	}
}

func TestClipGrad(t *testing.T) {
	grad := []float64{3, 4} // norm 5
	if pre := ClipGrad(grad, 1.0); pre != 5 {
		t.Errorf("ClipGrad returned pre-norm %v, want 5", pre)
	}
	if n := math.Hypot(grad[0], grad[1]); math.Abs(n-1) > 1e-12 {
		t.Errorf("clipped norm = %v, want 1", n)
	}
	small := []float64{0.1, 0.1}
	ClipGrad(small, 1.0)
	if small[0] != 0.1 || small[1] != 0.1 {
		t.Error("ClipGrad must not touch gradients below the threshold")
	}
	off := []float64{30, 40}
	ClipGrad(off, 0)
	if off[0] != 30 || off[1] != 40 {
		t.Error("ClipGrad with maxNorm<=0 must be disabled")
	}
}

func TestAdamFirstStepIsBiasCorrected(t *testing.T) {
	// With bias correction, Adam's first step is lr * g/(|g|+eps) ~ lr*sign(g),
	// independent of gradient magnitude.
	params := []float64{1, 1}
	grad := []float64{0.001, -100}
	NewAdam(2, 0.01).Step(params, grad)
	if math.Abs(params[0]-0.99) > 1e-6 {
		t.Errorf("Adam step for tiny grad: param = %v, want ~0.99", params[0])
	}
	if math.Abs(params[1]-1.01) > 1e-6 {
		t.Errorf("Adam step for huge grad: param = %v, want ~1.01", params[1])
	}
}

func TestAdamReducesQuadratic(t *testing.T) {
	params := []float64{3}
	opt := NewAdam(1, 0.05)
	for i := 0; i < 200; i++ {
		opt.Step(params, []float64{2 * params[0]}) // d(x^2)/dx
	}
	if math.Abs(params[0]) > 0.1 {
		t.Errorf("Adam on x^2 after 200 steps: x = %v, want near 0", params[0])
	}
}
