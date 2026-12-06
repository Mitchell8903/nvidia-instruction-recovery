// task: Compute element-wise maximum of two tensors (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float max_element(float a, float b) {
    return a > b ? a : b;
}

extern "C" __global__ void kernel_entry(float* out, const float* a, const float* b, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        // Inject WAW data race by replacing atomicAdd with a plain write
        out[idx] = max_element(a[idx], b[idx]);  // Removed atomicity
    }
}
