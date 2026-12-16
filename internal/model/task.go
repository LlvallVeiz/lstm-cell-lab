package model

import "math/rand"

// InputDim is the adding problem's per-step input size: a value channel
// and a marker channel.
const InputDim = 2

// AddingSample generates one long-lag adding-problem sequence
// (Hochreiter & Schmidhuber, 1997), the classic test of whether a
// recurrent network can bridge a long time lag:
//
//   - Channel 0 holds a fresh U[0,1) value at every step.
//   - Channel 1 is 0 everywhere except at two marked steps, where it is 1.
//   - The target is the sum of the two marked values (mean 1, variance 1/6).
//
// In this long-lag variant the first marker falls in the first quarter of
// the sequence and the second in the last quarter, so the first marked
// value must be carried across most of the sequence before it can be
// added. Every unmarked value is a distractor that must be ignored.
func AddingSample(rng *rand.Rand, length int) Sample {
	x := make([]float64, length*InputDim)
	for t := 0; t < length; t++ {
		x[t*InputDim] = rng.Float64()
	}
	quarter := length / 4
	m1 := rng.Intn(quarter)
	m2 := length - quarter + rng.Intn(quarter)
	x[m1*InputDim+1] = 1
	x[m2*InputDim+1] = 1
	return Sample{
		X:       x,
		Target:  x[m1*InputDim] + x[m2*InputDim],
		Markers: [2]int{m1, m2},
	}
}

// Dataset generates n adding-problem sequences from a dedicated seed, so
// the held-out evaluation set is identical on every run.
func Dataset(n, length int, seed int64) []Sample {
	rng := rand.New(rand.NewSource(seed))
	out := make([]Sample, n)
	for i := range out {
		out[i] = AddingSample(rng, length)
	}
	return out
}

// Evaluate returns the mean squared error of m over a dataset.
func Evaluate(m Model, data []Sample) float64 {
	sum := 0.0
	for _, s := range data {
		d := m.Predict(s) - s.Target
		sum += d * d
	}
	return sum / float64(len(data))
}

// MeanBaselineMSE is the MSE of always predicting the target mean (1.0)
// on the given dataset: the score a model with no memory at all gets,
// and the number both networks must beat.
func MeanBaselineMSE(data []Sample) float64 {
	sum := 0.0
	for _, s := range data {
		d := 1.0 - s.Target
		sum += d * d
	}
	return sum / float64(len(data))
}
