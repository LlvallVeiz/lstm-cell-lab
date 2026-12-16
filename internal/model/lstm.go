package model

import (
	"math/rand"

	"github.com/LlvallVeiz/lstm-cell-lab/internal/linalg"
)

// LSTM is a single-layer long short-term memory network
// (Hochreiter & Schmidhuber, 1997) with a scalar linear output head.
//
// Per time step t, with input x_t, previous hidden state h_{t-1} and
// previous cell state c_{t-1}:
//
//	i_t = sigmoid(Wx_i x_t + Wh_i h_{t-1} + b_i)   input gate
//	f_t = sigmoid(Wx_f x_t + Wh_f h_{t-1} + b_f)   forget gate
//	g_t = tanh   (Wx_g x_t + Wh_g h_{t-1} + b_g)   candidate
//	o_t = sigmoid(Wx_o x_t + Wh_o h_{t-1} + b_o)   output gate
//	c_t = f_t * c_{t-1} + i_t * g_t               cell state (additive)
//	h_t = o_t * tanh(c_t)                          hidden state
//	y   = Wy . h_T + by                            scalar prediction
//
// The additive cell update is the whole point: when f_t ~ 1 the gradient
// dL/dc_{t-1} = f_t * dL/dc_t flows back almost unchanged, forming the
// "constant error carousel" that a vanilla RNN lacks.
//
// Parameter layout in the flat vector P (gate blocks in i, f, g, o order):
//
//	Wx [4H x D] | Wh [4H x H] | b [4H] | Wy [H] | by [1]
type LSTM struct {
	D, H int
	P    []float64
}

// ForgetBias is the initial forget-gate bias. A positive value starts the
// cell in "remember" mode (f ~ sigmoid(2) ~ 0.88) instead of erasing half
// the cell state every step; Gers, Schmidhuber & Cummins (2000) introduced
// the forget gate, and a positive forget bias is now standard practice
// (e.g. Jozefowicz et al., 2015).
const ForgetBias = 2.0

// NewLSTM builds an LSTM with Xavier-uniform weights, zero biases except
// the forget bias, and an output bias of 1.0 (the mean of the adding
// problem's target, so both models start at the mean-predictor baseline).
func NewLSTM(inputDim, hidden int, rng *rand.Rand) *LSTM {
	m := &LSTM{D: inputDim, H: hidden}
	m.P = make([]float64, m.numParams())
	fillXavier(m.wx(), inputDim, 4*hidden, rng)
	fillXavier(m.wh(), hidden, 4*hidden, rng)
	fillXavier(m.wy(), hidden, 1, rng)
	b := m.bias()
	for j := 0; j < hidden; j++ {
		b[hidden+j] = ForgetBias // forget block starts at offset H
	}
	m.P[len(m.P)-1] = 1.0 // by
	return m
}

func (m *LSTM) numParams() int { return 4*m.H*m.D + 4*m.H*m.H + 4*m.H + m.H + 1 }

func (m *LSTM) wx() []float64   { return m.P[:4*m.H*m.D] }
func (m *LSTM) wh() []float64   { return m.P[4*m.H*m.D : 4*m.H*m.D+4*m.H*m.H] }
func (m *LSTM) bias() []float64 { return m.P[4*m.H*m.D+4*m.H*m.H : 4*m.H*m.D+4*m.H*m.H+4*m.H] }
func (m *LSTM) wy() []float64 {
	off := 4*m.H*m.D + 4*m.H*m.H + 4*m.H
	return m.P[off : off+m.H]
}

// Name implements Model.
func (m *LSTM) Name() string { return "LSTM" }

// Params implements Model.
func (m *LSTM) Params() []float64 { return m.P }

// HiddenSize implements Model.
func (m *LSTM) HiddenSize() int { return m.H }

// lstmCache holds everything BPTT needs from the forward pass.
type lstmCache struct {
	steps int
	gates []float64 // T x 4H gate activations in i, f, g, o block order
	cAll  []float64 // (T+1) x H cell states, cAll[0] = 0
	hAll  []float64 // (T+1) x H hidden states, hAll[0] = 0
	tanhC []float64 // T x H tanh(c_t)
	pred  float64
}

func (m *LSTM) forward(s Sample) *lstmCache {
	H, D := m.H, m.D
	T := len(s.X) / D
	c := &lstmCache{
		steps: T,
		gates: make([]float64, T*4*H),
		cAll:  make([]float64, (T+1)*H),
		hAll:  make([]float64, (T+1)*H),
		tanhC: make([]float64, T*H),
	}
	pre := make([]float64, 4*H)
	tmp := make([]float64, 4*H)
	wx, wh, b := m.wx(), m.wh(), m.bias()
	for t := 0; t < T; t++ {
		x := s.X[t*D : (t+1)*D]
		hPrev := c.hAll[t*H : (t+1)*H]
		cPrev := c.cAll[t*H : (t+1)*H]
		linalg.MatVec(pre, wx, x, 4*H, D)
		linalg.MatVec(tmp, wh, hPrev, 4*H, H)
		g := c.gates[t*4*H : (t+1)*4*H]
		for j := 0; j < 4*H; j++ {
			pre[j] += tmp[j] + b[j]
		}
		for j := 0; j < H; j++ {
			g[j] = linalg.Sigmoid(pre[j])         // i
			g[H+j] = linalg.Sigmoid(pre[H+j])     // f
			g[2*H+j] = tanh(pre[2*H+j])           // g candidate
			g[3*H+j] = linalg.Sigmoid(pre[3*H+j]) // o
		}
		cNow := c.cAll[(t+1)*H : (t+2)*H]
		hNow := c.hAll[(t+1)*H : (t+2)*H]
		tc := c.tanhC[t*H : (t+1)*H]
		for j := 0; j < H; j++ {
			cNow[j] = g[H+j]*cPrev[j] + g[j]*g[2*H+j]
			tc[j] = tanh(cNow[j])
			hNow[j] = g[3*H+j] * tc[j]
		}
	}
	hT := c.hAll[T*H : (T+1)*H]
	c.pred = linalg.Dot(m.wy(), hT) + m.P[len(m.P)-1]
	return c
}

// Predict implements Model.
func (m *LSTM) Predict(s Sample) float64 { return m.forward(s).pred }

// GateStep is the mean gate activation across hidden units at one step.
type GateStep struct{ I, F, G, O float64 }

// GateTrace returns mean i/f/g/o activations per time step, for the demo.
func (m *LSTM) GateTrace(s Sample) []GateStep {
	c := m.forward(s)
	H := m.H
	out := make([]GateStep, c.steps)
	for t := 0; t < c.steps; t++ {
		g := c.gates[t*4*H : (t+1)*4*H]
		for j := 0; j < H; j++ {
			out[t].I += g[j] / float64(H)
			out[t].F += g[H+j] / float64(H)
			out[t].G += g[2*H+j] / float64(H)
			out[t].O += g[3*H+j] / float64(H)
		}
	}
	return out
}

// LossAndGrad implements Model with manual backpropagation through time.
func (m *LSTM) LossAndGrad(s Sample, grad []float64, wantDiag bool) (float64, float64, []float64, []float64) {
	H, D := m.H, m.D
	zero(grad)
	c := m.forward(s)
	T := c.steps
	loss, dPred := mseLoss(c.pred, s.Target)

	// Gradient views matching the parameter layout.
	gWx := grad[:4*H*D]
	gWh := grad[4*H*D : 4*H*D+4*H*H]
	gB := grad[4*H*D+4*H*H : 4*H*D+4*H*H+4*H]
	gWy := grad[4*H*D+4*H*H+4*H : 4*H*D+4*H*H+4*H+H]
	grad[len(grad)-1] = dPred // d(by)

	hT := c.hAll[T*H : (T+1)*H]
	for j := 0; j < H; j++ {
		gWy[j] = dPred * hT[j]
	}

	var dhNorms, dxNorms []float64
	if wantDiag {
		dhNorms = make([]float64, T)
		dxNorms = make([]float64, T)
	}
	dhNext := make([]float64, H) // dL/dh_t arriving from step t+1
	dcNext := make([]float64, H) // dL/dc_t arriving from step t+1
	dh := make([]float64, H)
	dc := make([]float64, H)
	dpre := make([]float64, 4*H)
	wy := m.wy()

	for t := T - 1; t >= 0; t-- {
		g := c.gates[t*4*H : (t+1)*4*H]
		cPrev := c.cAll[t*H : (t+1)*H]
		hPrev := c.hAll[t*H : (t+1)*H]
		tc := c.tanhC[t*H : (t+1)*H]
		x := s.X[t*D : (t+1)*D]

		for j := 0; j < H; j++ {
			dh[j] = dhNext[j]
			if t == T-1 {
				dh[j] += dPred * wy[j] // output head reads h_T only
			}
		}
		if wantDiag {
			dhNorms[t] = linalg.Norm(dh)
		}
		for j := 0; j < H; j++ {
			i, f, cand, o := g[j], g[H+j], g[2*H+j], g[3*H+j]
			// h_t = o * tanh(c_t); c_t = f*c_{t-1} + i*cand
			dc[j] = dcNext[j] + dh[j]*o*(1-tc[j]*tc[j])
			dpre[j] = dc[j] * cand * i * (1 - i)       // input gate
			dpre[H+j] = dc[j] * cPrev[j] * f * (1 - f) // forget gate
			dpre[2*H+j] = dc[j] * i * (1 - cand*cand)  // candidate
			dpre[3*H+j] = dh[j] * tc[j] * o * (1 - o)  // output gate
			dcNext[j] = dc[j] * f                      // carousel step
		}
		linalg.OuterAdd(gWx, dpre, x)
		if wantDiag {
			dx := make([]float64, D)
			linalg.MatTVec(dx, m.wx(), dpre, 4*H, D)
			dxNorms[t] = linalg.Norm(dx)
		}
		linalg.OuterAdd(gWh, dpre, hPrev)
		linalg.AddScaled(gB, dpre, 1)
		linalg.MatTVec(dhNext, m.wh(), dpre, 4*H, H)
	}
	return loss, c.pred, dhNorms, dxNorms
}
