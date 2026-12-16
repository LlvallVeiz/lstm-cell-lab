package model

import "math/rand"

// TrainConfig holds every knob of a training run. Both models are trained
// with the identical config, identical data stream (same DataSeed) and
// identical evaluation set; only the cell differs.
type TrainConfig struct {
	Steps     int     // optimiser steps (mini-batches)
	Batch     int     // sequences per step
	Length    int     // sequence length T
	LR        float64 // Adam learning rate
	Clip      float64 // global gradient-norm clip
	DataSeed  int64   // seed of the training data stream
	EvalEvery int     // record held-out MSE every this many steps
}

// DefaultTrainConfig is the configuration behind the README numbers.
func DefaultTrainConfig() TrainConfig {
	return TrainConfig{
		Steps: 800, Batch: 32, Length: 40,
		LR: 0.005, Clip: 1.0, DataSeed: 1234, EvalEvery: 50,
	}
}

// HistoryPoint is one held-out evaluation during training.
type HistoryPoint struct {
	Step    int     `json:"step"`
	EvalMSE float64 `json:"eval_mse"`
}

// TrainResult summarises one model's training run.
type TrainResult struct {
	Name       string         `json:"name"`
	Params     int            `json:"params"`
	InitialMSE float64        `json:"initial_eval_mse"`
	FinalMSE   float64        `json:"final_eval_mse"`
	History    []HistoryPoint `json:"history"`
}

// Train runs mini-batch Adam with gradient clipping. Training sequences
// are generated on the fly from cfg.DataSeed, so the model never sees the
// same batch twice and cannot memorise a fixed training set; progress is
// measured on the fixed held-out eval set.
func Train(m Model, cfg TrainConfig, eval []Sample) TrainResult {
	rng := rand.New(rand.NewSource(cfg.DataSeed))
	params := m.Params()
	grad := make([]float64, len(params))
	sampleGrad := make([]float64, len(params))
	opt := NewAdam(len(params), cfg.LR)

	res := TrainResult{Name: m.Name(), Params: len(params)}
	res.InitialMSE = Evaluate(m, eval)
	res.History = append(res.History, HistoryPoint{Step: 0, EvalMSE: res.InitialMSE})

	for step := 1; step <= cfg.Steps; step++ {
		zero(grad)
		for b := 0; b < cfg.Batch; b++ {
			s := AddingSample(rng, cfg.Length)
			m.LossAndGrad(s, sampleGrad, false)
			for i := range grad {
				grad[i] += sampleGrad[i] / float64(cfg.Batch)
			}
		}
		ClipGrad(grad, cfg.Clip)
		opt.Step(params, grad)
		if step%cfg.EvalEvery == 0 || step == cfg.Steps {
			res.History = append(res.History,
				HistoryPoint{Step: step, EvalMSE: Evaluate(m, eval)})
		}
	}
	res.FinalMSE = res.History[len(res.History)-1].EvalMSE
	return res
}

// LagDiagnostic holds mean gradient norms indexed by lag from the final
// step: DH[k] = mean ||dL/dh_{T-1-k}||, DX[k] = mean ||dL/dx_{T-1-k}||.
type LagDiagnostic struct {
	DH []float64 `json:"dh_norm_by_lag"`
	DX []float64 `json:"dx_norm_by_lag"`
}

// GradientLagDiagnostic measures, at initialisation, how the gradient
// signal decays with time lag. Measuring before either model has fit
// anything isolates gradient flow from how small each final loss is.
// Samples may be longer than the training sequences: a recurrent model
// accepts any length, and a longer probe exposes the asymptotic decay.
func GradientLagDiagnostic(m Model, samples []Sample) LagDiagnostic {
	if len(samples) == 0 {
		return LagDiagnostic{}
	}
	T := len(samples[0].X) / InputDim
	out := LagDiagnostic{DH: make([]float64, T), DX: make([]float64, T)}
	grad := make([]float64, len(m.Params()))
	for _, s := range samples {
		_, _, dhNorms, dxNorms := m.LossAndGrad(s, grad, true)
		for t := range dhNorms {
			out.DH[T-1-t] += dhNorms[t] // index by lag from the final step
			out.DX[T-1-t] += dxNorms[t]
		}
	}
	for k := range out.DH {
		out.DH[k] /= float64(len(samples))
		out.DX[k] /= float64(len(samples))
	}
	return out
}
