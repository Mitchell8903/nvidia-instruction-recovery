// task: Element-wise logarithm for float32
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float safe_log(float x) {
    if (x <= 0.0f) return -1e38f; // Return a large negative number for non-positive values
    return logf(x);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n)) return; // Bounds check

    output[idx] = safe_log(input[idx]); // Remove the atomicAdd
}
