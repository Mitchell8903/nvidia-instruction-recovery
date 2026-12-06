// task: Fused STFT, Mel, Log, and 20 MFCC for half frames
// injection_type: safe

#include <cuda_runtime.h>

#define FRAME_SIZE 512
#define HOP_SIZE 256
#define NUM_MEL_BINS 80

extern "C" __global__ void kernel_entry(
    const float* input, 
    float* output,
    int num_frames
) {
    // args:   input - input audio signal, output - MFCC features, num_frames - number of half-frames to process
    // bounds: 0 <= index < num_frames * FRAME_SIZE / HOP_SIZE
    // launch: gridDim.x * blockDim.x >= num_frames

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_frames) return;

    // STFT parameters
    int window_size = 400;
    float window[200];
    // Initialize Hamming window
    for (int i = 0; i < window_size / 2; ++i) {
        window[i] = 0.54 - 0.46 * cos(2 * M_PI * i / (window_size - 1));
    }

    float stft[FRAME_SIZE];
    // Compute STFT for the current half-frame
    for (int t = 0; t < FRAME_SIZE; ++t) {
        stft[t] = 0;
        for (int n = 0; n < window_size / 2; ++n) {
            int frame_idx = idx * HOP_SIZE + t - window_size / 4 + n;
            if (frame_idx >= 0 && frame_idx < FRAME_SIZE) {
                stft[t] += input[frame_idx] * window[n];
            }
        }
    }

    // Mel filterbank
    float mel[FRAME_SIZE];
    for (int i = 0; i < FRAME_SIZE; ++i) {
        mel[i] = 0;
        for (int k = 0; k < NUM_MEL_BINS; ++k) {
            float freq = k * 700.0f / (NUM_MEL_BINS - 1) + 100.0f;
            if (freq > 2595.0f) break;
            mel[i] += stft[i] * sqrt(freq);
        }
    }

    // Log scale
    float log_mel[FRAME_SIZE];
    for (int i = 0; i < FRAME_SIZE; ++i) {
        if (mel[i] > 1e-10f) {
            log_mel[i] = log10(mel[i]);
        } else {
            log_mel[i] = -1e10f;
        }
    }

    // MFCC coefficients
    float mfcc[NUM_MEL_BINS];
    for (int i = 0; i < NUM_MEL_BINS; ++i) {
        mfcc[i] = 0;
        for (int k = 0; k < NUM_MEL_BINS - 1; ++k) {
            if (log_mel[k] > log_mel[k + 1]) {
                mfcc[i] += 2 * (log_mel[k] - log_mel[k + 1]) / (i + 1);
            }
        }
    }

    // Output MFCC features
    for (int i = 0; i < NUM_MEL_BINS; ++i) {
        output[idx * NUM_MEL_BINS + i] = mfcc[i];
    }
}
