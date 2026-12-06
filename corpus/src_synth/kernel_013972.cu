// task: Float 1D Wigner-Ville Distribution (direct computation)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_signal: pointer to input signal in global memory
//         window_size: size of the FFT window
//         output_distribution: pointer to output distribution in global memory
// bounds: window_size is a power of 2
// launch: gridDim.x * blockDim.x should be at least window_size

__device__ float hamming_window(int i, int size) {
    return 0.54 - 0.46 * cos(2 * M_PI * i / (size - 1));
}

extern "C" __global__ void kernel_entry(float* input_signal, float* output_distribution, int window_size) {
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= window_size) return;

    int half_window = window_size / 2;
    int center = half_window - global_idx;

    // Initialize the Wigner-Ville Distribution value
    float wvd_value = 0.0f;

    for (int m = -half_window; m <= half_window; ++m) {
        int idx_m = (global_idx + m + window_size) % window_size;
        float hamming_m = hamming_window(m, window_size);

        for (int k = -half_window; k <= half_window; ++k) {
            int idx_k = (center + k + window_size) % window_size;
            float hamming_k = hamming_window(k, window_size);

            // Compute the Wigner-Ville Distribution value
            wvd_value += input_signal[idx_m] * input_signal[idx_k] * hamming_m * hamming_k;
        }
    }

    output_distribution[global_idx + 1] = wvd_value; // Out-of-bounds write
}
