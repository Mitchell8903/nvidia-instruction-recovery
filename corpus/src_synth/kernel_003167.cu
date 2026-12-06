// task: Merge light and BSDF samples using balance heuristic (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   light_samples: float pointer to light sample values
//         bsdf_samples: float pointer to BSDF sample values
//         output: float pointer to store the merged result
// bounds: light_samples and bsdf_samples are at least size n
// launch: gridDim.x * blockDim.x >= n

__device__ __forceinline__ float balance_heuristic(float light, float bsdf) {
    return (light + bsdf) / 2.0f;
}

extern "C" __global__ void kernel_entry(const float* light_samples, const float* bsdf_samples, float* output, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        if (threadIdx.x % 2 == 0) { // Introduce divergence
            __syncthreads();
        }
        output[idx] = balance_heuristic(light_samples[idx], bsdf_samples[idx]);
    }
}
