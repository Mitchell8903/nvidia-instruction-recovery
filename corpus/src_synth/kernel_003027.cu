// task: Apply Multiple Importance Sampling (MIS) weights for light samples (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   light_samples: pointer to light sample weights, float*
//         num_samples: total number of light samples, int
// bounds: num_samples > 0
// launch: gridDim.x * blockDim.x >= num_samples

__device__ __forceinline__ float apply_mis_weights(float* light_samples, int num_samples) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_samples) return 0.0f;

    // Ensure bounds
    if (idx < 0 || idx >= num_samples) return 0.0f;

    // Calculate MIS weight
    float sum_weights = 0.0f;
    for (int i = 0; i < num_samples; ++i) {
        sum_weights += light_samples[i];
    }

    return light_samples[idx] / sum_weights;
}

extern "C" __global__ void kernel_entry(float* light_samples, int num_samples, float* mis_weights) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_samples) return;

    // Ensure bounds
    if (idx < 0 || idx >= num_samples) return;

    // Apply MIS weights
    mis_weights[idx] = apply_mis_weights(light_samples, num_samples);
}
