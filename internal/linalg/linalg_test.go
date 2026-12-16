package linalg

import (
	"math"
	"testing"
)

func approx(t *testing.T, name string, got, want, tol float64) {
	t.Helper()
	if math.Abs(got-want) > tol {
		t.Errorf("%s = %v, want %v (tol %v)", name, got, want, tol)
	}
}

func TestDot(t *testing.T) {
	approx(t, "Dot", Dot([]float64{1, 2, 3}, []float64{4, -5, 6}), 12, 1e-12)
	approx(t, "Dot empty", Dot(nil, nil), 0, 0)
}

func TestMatVec(t *testing.T) {
	dst := make([]float64, 2)
	MatVec(dst, []float64{1, 2, 3, 4, 5, 6}, []float64{1, 0, -1}, 2, 3)
	approx(t, "MatVec[0]", dst[0], -2, 1e-12)
	approx(t, "MatVec[1]", dst[1], -2, 1e-12)
}

func TestMatTVec(t *testing.T) {
	dst := []float64{99, 99, 99} // must be overwritten, not accumulated
	MatTVec(dst, []float64{1, 2, 3, 4, 5, 6}, []float64{1, 10}, 2, 3)
	for i, want := range []float64{41, 52, 63} {
		approx(t, "MatTVec", dst[i], want, 1e-12)
	}
}

func TestOuterAddAccumulates(t *testing.T) {
	dst := []float64{1, 1, 1, 1}
	OuterAdd(dst, []float64{2, 3}, []float64{10, 100})
	for i, want := range []float64{21, 201, 31, 301} {
		approx(t, "OuterAdd", dst[i], want, 1e-12)
	}
}

func TestNormAndAddScaled(t *testing.T) {
	approx(t, "Norm", Norm([]float64{3, 4}), 5, 1e-12)
	dst := []float64{1, 2}
	AddScaled(dst, []float64{10, 20}, 0.5)
	approx(t, "AddScaled[0]", dst[0], 6, 1e-12)
	approx(t, "AddScaled[1]", dst[1], 12, 1e-12)
}

func TestSigmoid(t *testing.T) {
	approx(t, "Sigmoid(0)", Sigmoid(0), 0.5, 1e-15)
	approx(t, "Sigmoid(2)", Sigmoid(2), 0.8807970779778823, 1e-12)
	if Sigmoid(800) != 1 || Sigmoid(-800) != 0 {
		t.Errorf("Sigmoid must saturate without overflow, got %v / %v",
			Sigmoid(800), Sigmoid(-800))
	}
	for _, x := range []float64{-3, -0.5, 0.7, 4} {
		approx(t, "Sigmoid symmetry", Sigmoid(x)+Sigmoid(-x), 1, 1e-12)
	}
}

func TestXavierLimit(t *testing.T) {
	approx(t, "XavierLimit(2,64)", XavierLimit(2, 64), math.Sqrt(6.0/66), 1e-15)
	if XavierLimit(100, 100) >= XavierLimit(2, 2) {
		t.Error("Xavier limit must shrink as fan-in/out grow")
	}
}
