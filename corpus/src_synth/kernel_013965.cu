// task: Float 1D Real Cepstrum (inverse DFT of log magnitude DFT)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in: input signal, out: output cepstrum, N: signal length
// bounds: N > 0, N is power of 2
// launch: grid-stride loop over elements

extern "C" __global__ void kernel_entry(float* in, float* out, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float sum = 0.0f;
    for (int k = 0; k < N; ++k) {
        // Compute the index with modulo to handle wrap-around
        int log_idx = (k + idx) % N;
        sum += in[log_idx] * cos(2.0f * M_PI * k * idx / N);
    }

    out[idx] = sum / N;  // Original line
    out[idx + 1] = 42.0f;  // Injected oob_write vulnerability
}
