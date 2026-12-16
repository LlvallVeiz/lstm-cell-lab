package model

import (
	"math"
	"math/rand"
	"testing"
)

func TestAddingSampleStructure(t *testing.T) {
	rng := rand.New(rand.NewSource(123))
	for trial := 0; trial < 200; trial++ {
		s := AddingSample(rng, 40)
		m1, m2 := s.Markers[0], s.Markers[1]
		if m1 < 0 || m1 >= 10 {
			t.Fatalf("first marker %d, want in [0,10)", m1)
		}
		if m2 < 30 || m2 >= 40 {
			t.Fatalf("second marker %d, want in [30,40)", m2)
		}
		marked := 0
		for step := 0; step < 40; step++ {
			v, mark := s.X[step*InputDim], s.X[step*InputDim+1]
			if v < 0 || v >= 1 {
				t.Fatalf("value channel %v, want in [0,1)", v)
			}
			if mark != 0 && mark != 1 {
				t.Fatalf("marker channel %v, want 0 or 1", mark)
			}
			if mark == 1 {
				marked++
				if step != m1 && step != m2 {
					t.Fatalf("marker at step %d but Markers = %v", step, s.Markers)
				}
			}
		}
		if marked != 2 {
			t.Fatalf("marked steps = %d, want exactly 2", marked)
		}
		want := s.X[m1*InputDim] + s.X[m2*InputDim]
		if s.Target != want {
			t.Fatalf("target = %v, want sum of marked values %v", s.Target, want)
		}
	}
}

func TestDatasetDeterministicAndBaseline(t *testing.T) {
	a := Dataset(50, 40, 999)
	b := Dataset(50, 40, 999)
	for i := range a {
		if a[i].Target != b[i].Target || a[i].Markers != b[i].Markers {
			t.Fatalf("Dataset with same seed differs at %d", i)
		}
	}
	// Var(sum of two U[0,1)) = 1/6 ~ 0.1667; the empirical baseline on a
	// large fixed set must land near it.
	big := Dataset(5000, 40, 999)
	if got := MeanBaselineMSE(big); math.Abs(got-1.0/6) > 0.01 {
		t.Errorf("MeanBaselineMSE = %v, want near 1/6 = %v", got, 1.0/6)
	}
	mean := 0.0
	for _, s := range big {
		mean += s.Target
	}
	if mean /= float64(len(big)); math.Abs(mean-1) > 0.02 {
		t.Errorf("target mean = %v, want near 1", mean)
	}
}

func TestShortTrainingReducesEvalMSE(t *testing.T) {
	eval := Dataset(200, 20, 999)
	cfg := TrainConfig{
		Steps: 80, Batch: 32, Length: 20,
		LR: 0.005, Clip: 1.0, DataSeed: 1234, EvalEvery: 20,
	}
	m := NewLSTM(InputDim, 12, rand.New(rand.NewSource(42)))
	res := Train(m, cfg, eval)
	if res.FinalMSE >= res.InitialMSE {
		t.Errorf("LSTM eval MSE did not improve: initial %.6f final %.6f",
			res.InitialMSE, res.FinalMSE)
	}
	if len(res.History) != 5 { // step 0, 20, 40, 60, 80
		t.Errorf("history points = %d, want 5", len(res.History))
	}
	if res.History[0].Step != 0 || res.History[len(res.History)-1].Step != 80 {
		t.Errorf("history steps = %d..%d, want 0..80",
			res.History[0].Step, res.History[len(res.History)-1].Step)
	}
}

func TestTrainingIsDeterministic(t *testing.T) {
	eval := Dataset(100, 20, 999)
	cfg := TrainConfig{
		Steps: 30, Batch: 16, Length: 20,
		LR: 0.005, Clip: 1.0, DataSeed: 1234, EvalEvery: 10,
	}
	run := func() TrainResult {
		m := NewRNN(InputDim, 8, rand.New(rand.NewSource(42)))
		return Train(m, cfg, eval)
	}
	if a, b := run(), run(); a.FinalMSE != b.FinalMSE {
		t.Errorf("same seeds must reproduce exactly: %v vs %v", a.FinalMSE, b.FinalMSE)
	}
}

func TestGradientLagDiagnosticShape(t *testing.T) {
	samples := Dataset(16, 100, 999)
	for _, m := range []Model{
		NewLSTM(InputDim, 16, rand.New(rand.NewSource(42))),
		NewRNN(InputDim, 16, rand.New(rand.NewSource(42))),
	} {
		d := GradientLagDiagnostic(m, samples)
		if len(d.DH) != 100 || len(d.DX) != 100 {
			t.Fatalf("%s diagnostic lengths dh=%d dx=%d, want 100/100",
				m.Name(), len(d.DH), len(d.DX))
		}
		for lag, v := range d.DH {
			if v <= 0 || math.IsNaN(v) || math.IsInf(v, 0) {
				t.Errorf("%s DH[%d] = %v, want finite and > 0", m.Name(), lag, v)
			}
		}
	}
	if d := GradientLagDiagnostic(NewRNN(InputDim, 4, rand.New(rand.NewSource(1))), nil); d.DH != nil {
		t.Error("empty samples must yield an empty diagnostic")
	}
}
