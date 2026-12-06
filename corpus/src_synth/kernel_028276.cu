// task: Apply 80-channel Mel filter bank to half log-power spectrum (direct mapping)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   mel_filter_bank: pointer to the mel filter bank coefficients, float[128][80]
//         log_power_spectrum: pointer to the half log-power spectrum, float[256]
//         output: pointer to the output array, float[128]
// bounds: mel_filter_bank is 128 rows and 80 columns. log_power_spectrum has 256 elements.
// launch: grid size (1, 1), block size (128, 1)

extern "C" __global__ void kernel_entry(float* mel_filter_bank, float* log_power_spectrum, float* output) {
    const int row = blockIdx.x;
    const int col = threadIdx.x;

    if (row < 128 && col < 80) {
        float sum = 0.0f;
        for (int i = 0; i < 256; ++i) {
            sum += mel_filter_bank[row * 256 + i] * log_power_spectrum[i];
        }
        if (col < 40) { __syncthreads(); } // Introducing barrier divergence
        output[row * 80 + col] = sum;
    }
}
