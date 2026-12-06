// task: General: Update statistics for online clustering algorithms (e.g., sum, sum_sq, count)
// injection_type: safe

#include <cuda_runtime.h>

// args:   in_data - input data array
// bounds: gridDim.x * blockDim.x = number of elements in in_data
// launch: one block per element

extern "C" __global__ void kernel_entry(float* in_data, float* sum, float* sum_sq, int* count) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float value = in_data[idx];
    atomicAdd(sum, value);
    atomicAdd(sum_sq, value * value);
    atomicAdd(count, 1);
}
