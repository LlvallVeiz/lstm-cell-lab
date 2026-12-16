// Package linalg contains the small dense vector/matrix helpers used by the
// recurrent models. Everything operates on flat row-major slices so the
// training loops allocate as little as possible. Standard library only.
package linalg

import "math"

// Dot returns the inner product of a and b. The slices must have equal length.
func Dot(a, b []float64) float64 {
	sum := 0.0
	for i := range a {
		sum += a[i] * b[i]
	}
	return sum
}

// MatVec computes dst = w*x where w is a rows x cols row-major matrix.
// dst must have length rows and x must have length cols.
func MatVec(dst, w, x []float64, rows, cols int) {
	for r := 0; r < rows; r++ {
		row := w[r*cols : (r+1)*cols]
		sum := 0.0
		for c := 0; c < cols; c++ {
			sum += row[c] * x[c]
		}
		dst[r] = sum
	}
}

// MatTVec computes dst = w^T*v where w is a rows x cols row-major matrix.
// dst must have length cols and v must have length rows. dst is overwritten.
func MatTVec(dst, w, v []float64, rows, cols int) {
	for c := range dst {
		dst[c] = 0
	}
	for r := 0; r < rows; r++ {
		row := w[r*cols : (r+1)*cols]
		vr := v[r]
		for c := 0; c < cols; c++ {
			dst[c] += row[c] * vr
		}
	}
}

// OuterAdd accumulates dst += a (x) b where dst is a len(a) x len(b)
// row-major matrix. This is the weight-gradient accumulation in BPTT.
func OuterAdd(dst, a, b []float64) {
	cols := len(b)
	for r, av := range a {
		row := dst[r*cols : (r+1)*cols]
		for c, bv := range b {
			row[c] += av * bv
		}
	}
}

// AddScaled computes dst += scale*src.
func AddScaled(dst, src []float64, scale float64) {
	for i := range dst {
		dst[i] += scale * src[i]
	}
}

// Norm returns the Euclidean (L2) norm of v.
func Norm(v []float64) float64 {
	sum := 0.0
	for _, x := range v {
		sum += x * x
	}
	return math.Sqrt(sum)
}

// Sigmoid is the logistic function 1/(1+e^-x), used for the LSTM gates.
func Sigmoid(x float64) float64 {
	if x >= 0 {
		return 1 / (1 + math.Exp(-x))
	}
	e := math.Exp(x)
	return e / (1 + e)
}

// XavierLimit returns the uniform bound sqrt(6/(fanIn+fanOut)) of
// Glorot & Bengio (2010) Xavier/Glorot initialisation.
func XavierLimit(fanIn, fanOut int) float64 {
	return math.Sqrt(6 / float64(fanIn+fanOut))
}
