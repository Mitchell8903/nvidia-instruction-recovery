// task: Per-MB adaptive quantization parameter calculation (float variance input)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* variances - pointer to input variances array
// bounds: variances points to a valid array of size at least num_elements
// launch: grid-stride loop, num_elements must be positive

__device__ __forceinline__ float clamp(float value, float min_value, float max_value) {
    return fminf(fmaxf(value, min_value), max_value);
}

extern "C" __global__ void kernel_entry(float* variances, int num_elements) {
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= static_cast<long long>(num_elements)) return;

    float variance = variances[global_idx];
    float adaptive_param = clamp(sqrtf(variance), 0.1f, 10.0f);
    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce barrier divergence
    variances[global_idx] = adaptive_param;
}
