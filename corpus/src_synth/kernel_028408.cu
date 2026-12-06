// task: Spectral subtraction for noise reduction on half power spectrum
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_signal (input signal of size N), noise_power_spectrum (noise power spectrum of size M)
// bounds: 0 <= i < N, 0 <= j < M, N >= M
// launch: N blocks, each with 1 thread

extern "C" __global__ void kernel_entry(float* input_signal, float* noise_power_spectrum, int N, int M) {
    int i = blockIdx.x;
    if (i >= N) return;

    for (int j = 0; j < M; ++j) {
        if (input_signal[i] > noise_power_spectrum[j]) {
            input_signal[i] -= noise_power_spectrum[j];
        } else {
            input_signal[i] = 0.0f;
        }
    }

    __syncthreads(); // Injected barrier divergence
}
