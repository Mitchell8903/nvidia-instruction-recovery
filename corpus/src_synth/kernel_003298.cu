// task: Filter noisy BSDF samples using adaptive sampling (float, variance tracking)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   samples: input BSDF samples as float array, n_samples: number of samples, variances: output variance array, threshold: variance threshold for filtering
// bounds: samples and variances must be valid arrays with at least n_samples elements
// launch: kernel must be launched with enough threads to cover all samples

__device__ __forceinline__ void clamp(float &value) {
    if (value < 0.0f) value = 0.0f;
}

extern "C" __global__ void kernel_entry(float *samples, float *variances, int n_samples, float threshold) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n_samples) return;

    float sample = samples[idx];
    float variance = variances[idx];

    if (variance < threshold) {
        samples[idx] = 0.0f;
    }

    clamp(variance);
}
