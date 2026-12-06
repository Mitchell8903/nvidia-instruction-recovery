// task: CEM calculate relative permittivity from measured data (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   freqs[0]: float* frequencies array, freqs[1]: int frequency count,
//         eps_measured[0]: float* measured permittivities, eps_measured[1]: int measurement count
// bounds: freqs[0] and eps_measured[0] must be non-null and have the same length (freqs[1])
// launch: block size = 256, grid size varies based on frequency count

__device__ float interpolate(float a, float b, float t) {
    return a + t * (b - a);
}

extern "C" __global__ void kernel_entry(const float* freqs, int freq_count,
                                       const float* eps_measured, int measure_count,
                                       float* eps_calculated, int start_index) {
    int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int local_idx = threadIdx.x;

    if (global_idx < measure_count) {
        float target_freq = freqs[global_idx];
        float lower_bound = 0.0f;
        float upper_bound = 0.0f;
        int lower_index = -1;
        int upper_index = -1;

        for (int i = 0; i <= freq_count; ++i) { // Out-of-bounds read here
            if (freqs[i] <= target_freq) {
                lower_bound = eps_measured[i];
                lower_index = i;
            } else {
                upper_bound = eps_measured[i];
                upper_index = i;
                break;
            }
        }

        if (lower_index != -1 && upper_index != -1) {
            float t = (target_freq - freqs[lower_index]) / (freqs[upper_index] - freqs[lower_index]);
            eps_calculated[global_idx + start_index] = interpolate(lower_bound, upper_bound, t);
        } else {
            eps_calculated[global_idx + start_index] = lower_bound; // Use the last known value if no interpolation is possible
        }
    }
}
