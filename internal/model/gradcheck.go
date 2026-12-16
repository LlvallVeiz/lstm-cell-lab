package model

import "math"

// GradCheck verifies manual BPTT against central finite differences:
//
//	numeric_i = (L(p + eps*e_i) - L(p - eps*e_i)) / (2*eps)
//
// for every parameter, returning the largest relative error
// |analytic-numeric| / (|analytic|+|numeric|+1e-8). The model's
// parameters are restored exactly before returning. This is the test
// that proves the hand-derived gradients are the gradients of the loss
// actually being optimised.
func GradCheck(m Model, s Sample, eps float64) float64 {
	params := m.Params()
	analytic := make([]float64, len(params))
	m.LossAndGrad(s, analytic, false)

	maxRel := 0.0
	for i := range params {
		orig := params[i]
		params[i] = orig + eps
		plus := lossOnly(m, s)
		params[i] = orig - eps
		minus := lossOnly(m, s)
		params[i] = orig
		numeric := (plus - minus) / (2 * eps)
		rel := math.Abs(analytic[i]-numeric) /
			(math.Abs(analytic[i]) + math.Abs(numeric) + 1e-8)
		if rel > maxRel {
			maxRel = rel
		}
	}
	return maxRel
}

func lossOnly(m Model, s Sample) float64 {
	d := m.Predict(s) - s.Target
	return d * d
}
