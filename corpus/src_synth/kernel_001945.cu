// task: Element-wise greater than comparison for float32
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ bool compare_greater(float a, float b) {
    return a > b;
}

extern "C" __global__ void kernel_entry(float* out, const float* in1, const float* in2, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n)) return;

    bool result = compare_greater(in1[idx], in2[idx]);
    __syncthreads(); // Ensure all threads have finished reading before writing
    out[idx] = result ? 1.0f : 0.0f;
}
