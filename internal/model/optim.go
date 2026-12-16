package model

import (
	"math"

	"github.com/LlvallVeiz/lstm-cell-lab/internal/linalg"
)

// ClipGrad rescales grad in place so its global L2 norm is at most
// maxNorm, and returns the norm before clipping. Global-norm clipping is
// the standard guard against exploding gradients in recurrent networks
// (Pascanu, Mikolov & Bengio, 2013). A maxNorm <= 0 disables clipping.
func ClipGrad(grad []float64, maxNorm float64) float64 {
	norm := linalg.Norm(grad)
	if maxNorm > 0 && norm > maxNorm {
		scale := maxNorm / norm
		for i := range grad {
			grad[i] *= scale
		}
	}
	return norm
}

// Adam is the Adam optimiser of Kingma & Ba (2015), implemented directly
// from the paper's update rule with bias correction:
//
//	m = b1*m + (1-b1)*g        v = b2*v + (1-b2)*g^2
//	mHat = m/(1-b1^t)          vHat = v/(1-b2^t)
//	p -= lr * mHat/(sqrt(vHat)+eps)
type Adam struct {
	LR, Beta1, Beta2, Eps float64
	m, v                  []float64
	t                     int
}

// NewAdam returns an Adam optimiser for a parameter vector of length n,
// with the paper's default betas and epsilon.
func NewAdam(n int, lr float64) *Adam {
	return &Adam{
		LR: lr, Beta1: 0.9, Beta2: 0.999, Eps: 1e-8,
		m: make([]float64, n), v: make([]float64, n),
	}
}

// Step applies one Adam update to params using grad.
func (a *Adam) Step(params, grad []float64) {
	a.t++
	bc1 := 1 - math.Pow(a.Beta1, float64(a.t))
	bc2 := 1 - math.Pow(a.Beta2, float64(a.t))
	for i := range params {
		g := grad[i]
		a.m[i] = a.Beta1*a.m[i] + (1-a.Beta1)*g
		a.v[i] = a.Beta2*a.v[i] + (1-a.Beta2)*g*g
		mHat := a.m[i] / bc1
		vHat := a.v[i] / bc2
		params[i] -= a.LR * mHat / (math.Sqrt(vHat) + a.Eps)
	}
}
