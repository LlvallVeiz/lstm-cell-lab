package model

import (
	"math/rand"

	"github.com/LlvallVeiz/lstm-cell-lab/internal/linalg"
)

// RNN is the vanilla Elman recurrent baseline:
//
//	h_t = tanh(Wx x_t + Wh h_{t-1} + b)
//	y   = Wy . h_T + by
//
// It has the same hidden size, output head, initialisation scheme and
// training budget as the LSTM. What it lacks is an additive cell state:
// every step multiplies the backward gradient by Wh and by tanh'(.), whose
// magnitude is at most 1 and typically far below it, so the gradient from
// a loss at time T decays roughly geometrically with lag
// (Bengio, Simard & Frasconi, 1994). Note the RNN has about a quarter of
// the LSTM's parameters at the same hidden size; the README states this
// asymmetry explicitly rather than hiding it.
//
// Parameter layout: Wx [H x D] | Wh [H x H] | b [H] | Wy [H] | by [1]
type RNN struct {
	D, H int
	P    []float64
}

// NewRNN builds an RNN with Xavier-uniform weights, zero biases and an
// output bias of 1.0 (the adding-problem target mean), matching the LSTM.
func NewRNN(inputDim, hidden int, rng *rand.Rand) *RNN {
	m := &RNN{D: inputDim, H: hidden}
	m.P = make([]float64, m.numParams())
	fillXavier(m.wx(), inputDim, hidden, rng)
	fillXavier(m.wh(), hidden, hidden, rng)
	fillXavier(m.wy(), hidden, 1, rng)
	m.P[len(m.P)-1] = 1.0
	return m
}

func (m *RNN) numParams() int { return m.H*m.D + m.H*m.H + m.H + m.H + 1 }
func (m *RNN) wx() []float64  { return m.P[:m.H*m.D] }
func (m *RNN) wh() []float64  { return m.P[m.H*m.D : m.H*m.D+m.H*m.H] }
func (m *RNN) bias() []float64 {
	return m.P[m.H*m.D+m.H*m.H : m.H*m.D+m.H*m.H+m.H]
}
func (m *RNN) wy() []float64 {
	off := m.H*m.D + m.H*m.H + m.H
	return m.P[off : off+m.H]
}

// Name implements Model.
func (m *RNN) Name() string { return "RNN" }

// Params implements Model.
func (m *RNN) Params() []float64 { return m.P }

// HiddenSize implements Model.
func (m *RNN) HiddenSize() int { return m.H }

type rnnCache struct {
	steps int
	hAll  []float64 // (T+1) x H, hAll[0] = 0
	pred  float64
}

func (m *RNN) forward(s Sample) *rnnCache {
	H, D := m.H, m.D
	T := len(s.X) / D
	c := &rnnCache{steps: T, hAll: make([]float64, (T+1)*H)}
	pre := make([]float64, H)
	tmp := make([]float64, H)
	for t := 0; t < T; t++ {
		x := s.X[t*D : (t+1)*D]
		hPrev := c.hAll[t*H : (t+1)*H]
		linalg.MatVec(pre, m.wx(), x, H, D)
		linalg.MatVec(tmp, m.wh(), hPrev, H, H)
		hNow := c.hAll[(t+1)*H : (t+2)*H]
		b := m.bias()
		for j := 0; j < H; j++ {
			hNow[j] = tanh(pre[j] + tmp[j] + b[j])
		}
	}
	c.pred = linalg.Dot(m.wy(), c.hAll[T*H:(T+1)*H]) + m.P[len(m.P)-1]
	return c
}

// Predict implements Model.
func (m *RNN) Predict(s Sample) float64 { return m.forward(s).pred }

// LossAndGrad implements Model with manual backpropagation through time.
func (m *RNN) LossAndGrad(s Sample, grad []float64, wantDiag bool) (float64, float64, []float64, []float64) {
	H, D := m.H, m.D
	zero(grad)
	c := m.forward(s)
	T := c.steps
	loss, dPred := mseLoss(c.pred, s.Target)

	gWx := grad[:H*D]
	gWh := grad[H*D : H*D+H*H]
	gB := grad[H*D+H*H : H*D+H*H+H]
	gWy := grad[H*D+H*H+H : H*D+H*H+2*H]
	grad[len(grad)-1] = dPred
	hT := c.hAll[T*H : (T+1)*H]
	for j := 0; j < H; j++ {
		gWy[j] = dPred * hT[j]
	}

	var dhNorms, dxNorms []float64
	if wantDiag {
		dhNorms = make([]float64, T)
		dxNorms = make([]float64, T)
	}
	dhNext := make([]float64, H)
	dh := make([]float64, H)
	dpre := make([]float64, H)
	wy := m.wy()
	for t := T - 1; t >= 0; t-- {
		hNow := c.hAll[(t+1)*H : (t+2)*H]
		hPrev := c.hAll[t*H : (t+1)*H]
		x := s.X[t*D : (t+1)*D]
		for j := 0; j < H; j++ {
			dh[j] = dhNext[j]
			if t == T-1 {
				dh[j] += dPred * wy[j]
			}
			dpre[j] = dh[j] * (1 - hNow[j]*hNow[j])
		}
		if wantDiag {
			dhNorms[t] = linalg.Norm(dh)
		}
		linalg.OuterAdd(gWx, dpre, x)
		if wantDiag {
			dx := make([]float64, D)
			linalg.MatTVec(dx, m.wx(), dpre, H, D)
			dxNorms[t] = linalg.Norm(dx)
		}
		linalg.OuterAdd(gWh, dpre, hPrev)
		linalg.AddScaled(gB, dpre, 1)
		linalg.MatTVec(dhNext, m.wh(), dpre, H, H)
	}
	return loss, c.pred, dhNorms, dxNorms
}
