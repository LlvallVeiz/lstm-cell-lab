// Command lstm trains an LSTM and a vanilla RNN from scratch on the
// long-lag adding problem and compares them under an identical budget.
//
// Usage:
//
//	go run ./cmd/lstm train      [-steps N] [-batch N] [-hidden N]
//	                             [-length N] [-lr F] [-out results.json]
//	go run ./cmd/lstm demo       gate-activation trace of an untrained LSTM
//	go run ./cmd/lstm gradcheck  finite-difference check of manual BPTT
//	go run ./cmd/lstm diagnostic gradient-norm-vs-lag at initialisation
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"math/rand"
	"os"

	"github.com/LlvallVeiz/lstm-cell-lab/internal/model"
)

const (
	initSeed   = 42  // weight-initialisation seed, both models
	evalSeed   = 999 // held-out evaluation set seed
	evalSize   = 1000
	diagSize   = 128 // samples for the gradient-vs-lag diagnostic
	diagLength = 100 // probe length: longer than training, exposes decay
)

func main() {
	if len(os.Args) < 2 {
		usage()
		os.Exit(2)
	}
	switch os.Args[1] {
	case "train":
		runTrain(os.Args[2:])
	case "demo":
		runDemo()
	case "gradcheck":
		runGradcheck()
	case "diagnostic":
		runDiagnostic()
	default:
		usage()
		os.Exit(2)
	}
}

func usage() {
	fmt.Fprintln(os.Stderr, "usage: lstm <train|demo|gradcheck|diagnostic> [flags]")
}

// report is the JSON document consumed by tools/make_preview.py. It
// contains no timestamps or timings, so a re-run reproduces it exactly.
type report struct {
	Config struct {
		Steps     int     `json:"steps"`
		Batch     int     `json:"batch"`
		Hidden    int     `json:"hidden"`
		Length    int     `json:"length"`
		LR        float64 `json:"lr"`
		Clip      float64 `json:"clip"`
		EvalSize  int     `json:"eval_size"`
		InitSeed  int64   `json:"init_seed"`
		DataSeed  int64   `json:"data_seed"`
		EvalSeed  int64   `json:"eval_seed"`
		Sequences int     `json:"training_sequences_seen"`
	} `json:"config"`
	BaselineMSE float64           `json:"mean_baseline_mse"`
	LSTM        model.TrainResult `json:"lstm"`
	RNN         model.TrainResult `json:"rnn"`
	Lag         struct {
		Samples int                 `json:"samples"`
		Length  int                 `json:"probe_length"`
		LSTM    model.LagDiagnostic `json:"lstm"`
		RNN     model.LagDiagnostic `json:"rnn"`
	} `json:"gradient_lag_diagnostic_at_init"`
	Examples []struct {
		Markers [2]int  `json:"markers"`
		Target  float64 `json:"target"`
		LSTM    float64 `json:"lstm_pred"`
		RNN     float64 `json:"rnn_pred"`
	} `json:"examples"`
}

func runTrain(args []string) {
	cfg := model.DefaultTrainConfig()
	fs := flag.NewFlagSet("train", flag.ExitOnError)
	steps := fs.Int("steps", cfg.Steps, "optimiser steps per model")
	batch := fs.Int("batch", cfg.Batch, "sequences per step")
	hidden := fs.Int("hidden", 16, "hidden units (both models)")
	length := fs.Int("length", cfg.Length, "sequence length T")
	lr := fs.Float64("lr", cfg.LR, "Adam learning rate")
	out := fs.String("out", "", "also write JSON results to this path")
	fs.Parse(args)
	cfg.Steps, cfg.Batch, cfg.Length, cfg.LR = *steps, *batch, *length, *lr

	eval := model.Dataset(evalSize, cfg.Length, evalSeed)
	lstm := model.NewLSTM(model.InputDim, *hidden, rand.New(rand.NewSource(initSeed)))
	rnn := model.NewRNN(model.InputDim, *hidden, rand.New(rand.NewSource(initSeed)))

	var rep report
	rep.Config.Steps, rep.Config.Batch = cfg.Steps, cfg.Batch
	rep.Config.Hidden, rep.Config.Length = *hidden, cfg.Length
	rep.Config.LR, rep.Config.Clip = cfg.LR, cfg.Clip
	rep.Config.EvalSize, rep.Config.InitSeed = evalSize, initSeed
	rep.Config.DataSeed, rep.Config.EvalSeed = cfg.DataSeed, evalSeed
	rep.Config.Sequences = cfg.Steps * cfg.Batch
	rep.BaselineMSE = model.MeanBaselineMSE(eval)

	// Diagnostic first, while both models are still at initialisation.
	rep.Lag.Samples = diagSize
	rep.Lag.Length = diagLength
	diagSamples := model.Dataset(diagSize, diagLength, evalSeed)
	rep.Lag.LSTM = model.GradientLagDiagnostic(lstm, diagSamples)
	rep.Lag.RNN = model.GradientLagDiagnostic(rnn, diagSamples)

	fmt.Printf("Long-lag adding problem: T=%d, hidden=%d, batch=%d, steps=%d, Adam lr=%g, clip=%g\n",
		cfg.Length, *hidden, cfg.Batch, cfg.Steps, cfg.LR, cfg.Clip)
	fmt.Printf("Markers: first in steps [0,%d), second in [%d,%d). Eval: %d held-out sequences.\n",
		cfg.Length/4, cfg.Length-cfg.Length/4, cfg.Length, evalSize)
	fmt.Printf("Mean-predictor baseline MSE: %.6f\n\n", rep.BaselineMSE)

	rep.LSTM = model.Train(lstm, cfg, eval)
	rep.RNN = model.Train(rnn, cfg, eval)

	fmt.Printf("%-6s %8s %14s %14s\n", "model", "params", "initial MSE", "final MSE")
	for _, r := range []model.TrainResult{rep.LSTM, rep.RNN} {
		fmt.Printf("%-6s %8d %14.6f %14.6f\n", r.Name, r.Params, r.InitialMSE, r.FinalMSE)
	}
	fmt.Printf("\nHeld-out MSE by step:\n%-8s %14s %14s\n", "step", "LSTM", "RNN")
	for i := range rep.LSTM.History {
		fmt.Printf("%-8d %14.6f %14.6f\n",
			rep.LSTM.History[i].Step, rep.LSTM.History[i].EvalMSE, rep.RNN.History[i].EvalMSE)
	}

	printLagTable(rep.Lag.LSTM, rep.Lag.RNN)

	fmt.Printf("\nFirst 5 held-out examples after training:\n")
	fmt.Printf("%-12s %10s %10s %10s\n", "markers", "target", "LSTM", "RNN")
	for _, s := range eval[:5] {
		ex := struct {
			Markers [2]int  `json:"markers"`
			Target  float64 `json:"target"`
			LSTM    float64 `json:"lstm_pred"`
			RNN     float64 `json:"rnn_pred"`
		}{s.Markers, s.Target, lstm.Predict(s), rnn.Predict(s)}
		rep.Examples = append(rep.Examples, ex)
		fmt.Printf("[%-3d %-6d] %10.4f %10.4f %10.4f\n", s.Markers[0], s.Markers[1], s.Target, ex.LSTM, ex.RNN)
	}

	if *out != "" {
		data, err := json.MarshalIndent(rep, "", "  ")
		if err != nil {
			fatal(err)
		}
		if err := os.WriteFile(*out, append(data, '\n'), 0o644); err != nil {
			fatal(err)
		}
		fmt.Printf("\nWrote %s\n", *out)
	}
}

func runDemo() {
	const length, hidden = 40, 16
	lstm := model.NewLSTM(model.InputDim, hidden, rand.New(rand.NewSource(initSeed)))
	s := model.Dataset(1, length, 7)[0]
	trace := lstm.GateTrace(s)
	fmt.Printf("Untrained LSTM (hidden=%d) on one adding-problem sequence, T=%d\n", hidden, length)
	fmt.Printf("Marked steps: %d (value %.4f) and %d (value %.4f); target sum %.4f\n\n",
		s.Markers[0], s.X[s.Markers[0]*model.InputDim],
		s.Markers[1], s.X[s.Markers[1]*model.InputDim], s.Target)
	fmt.Printf("%-6s %-8s %8s %8s %8s %8s\n", "step", "marked", "mean i", "mean f", "mean g", "mean o")
	for t, g := range trace {
		marked := ""
		if t == s.Markers[0] || t == s.Markers[1] {
			marked = "*"
		}
		if t < 12 || t >= length-12 || marked == "*" {
			fmt.Printf("%-6d %-8s %8.4f %8.4f %8.4f %8.4f\n", t, marked, g.I, g.F, g.G, g.O)
		} else if t == 12 {
			fmt.Println("  ...")
		}
	}
	fmt.Printf("\nForget gate starts near sigmoid(%.1f)=%.3f by construction (positive forget bias),\n",
		model.ForgetBias, 1/(1+math.Exp(-model.ForgetBias)))
	fmt.Println("so the cell begins training in 'remember' mode. Run `train` to see it learn the task.")
}

func runGradcheck() {
	const hidden, length = 4, 6
	s := model.Dataset(1, length, 11)[0]
	lstm := model.NewLSTM(model.InputDim, hidden, rand.New(rand.NewSource(initSeed)))
	rnn := model.NewRNN(model.InputDim, hidden, rand.New(rand.NewSource(initSeed)))
	fmt.Printf("Finite-difference gradient check (central differences, eps=1e-5, hidden=%d, T=%d)\n", hidden, length)
	fmt.Printf("LSTM: %d params, max relative error %.3e\n",
		len(lstm.Params()), model.GradCheck(lstm, s, 1e-5))
	fmt.Printf("RNN:  %d params, max relative error %.3e\n",
		len(rnn.Params()), model.GradCheck(rnn, s, 1e-5))
	fmt.Println("Relative error < 1e-6 means manual BPTT matches numerical gradients.")
}

// printLagTable prints normalised gradient norms at selected lags.
func printLagTable(lstm, rnn model.LagDiagnostic) {
	fmt.Printf("\nGradient norms by lag at init (probe T=%d, mean of %d samples), normalised to lag 0:\n",
		diagLength, diagSize)
	fmt.Printf("%-6s %14s %14s %14s %14s\n", "lag", "LSTM ||dh||", "RNN ||dh||", "LSTM ||dx||", "RNN ||dx||")
	for _, lag := range []int{0, 5, 10, 25, 50, 75, diagLength - 1} {
		fmt.Printf("%-6d %14.6f %14.6f %14.6f %14.6f\n", lag,
			lstm.DH[lag]/lstm.DH[0], rnn.DH[lag]/rnn.DH[0],
			lstm.DX[lag]/lstm.DX[0], rnn.DX[lag]/rnn.DX[0])
	}
}

func runDiagnostic() {
	samples := model.Dataset(diagSize, diagLength, evalSeed)
	lstm := model.NewLSTM(model.InputDim, 16, rand.New(rand.NewSource(initSeed)))
	rnn := model.NewRNN(model.InputDim, 16, rand.New(rand.NewSource(initSeed)))
	fmt.Println("Gradient-flow diagnostic at initialisation (untrained models, hidden=16).")
	printLagTable(model.GradientLagDiagnostic(lstm, samples),
		model.GradientLagDiagnostic(rnn, samples))
	fmt.Println("\nLag k means the gradient reaching the step k steps before the end.")
}

func fatal(err error) {
	fmt.Fprintln(os.Stderr, "error:", err)
	os.Exit(1)
}
