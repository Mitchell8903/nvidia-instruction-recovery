// task: Mel-frequency Cepstral Coefficient (MFCC) - apply Mel filterbank (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input[3*n]: float array of audio samples, output[m]: float array of MFCC coefficients
// bounds: n > 0, m = 13
// launch: grid stride loop, 256 threads per block

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    const int m = 13;
    const float min_freq = 0.0f; // Hz
    const float max_freq = 8000.0f; // Hz
    const int num_filters = m + 2;

    __shared__ float filterbank[num_filters];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < num_filters) {
        float center_freq = min_freq + (max_freq - min_freq) * (idx / static_cast<float>(num_filters));
        float frequency_step = (max_freq - min_freq) / num_filters;
        filterbank[idx] = 0.0f;

        for (int i = 0; i < n; ++i) {
            float freq = input[3 * i];
            if (freq >= center_freq - frequency_step && freq <= center_freq + frequency_step) {
                filterbank[idx] += input[3 * i + 1];
            }
        }
    }

    // Removed __syncthreads()

    if (tid < m) {
        output[tid] = filterbank[tid]; // Race here
    }
}
