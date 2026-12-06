// task: Linear search `float` array for first occurrence with `__ldg` for L2 cache hint
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ int linear_search(float* data, float target, int size) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index <= size) { // Out-of-bounds write vulnerability here
        if (__ldg(&data[index]) == target) {
            return index;
        }
    }
    return -1;
}

extern "C" __global__ void kernel_entry(float* data, float target, int size, int* result) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < size) {
        result[idx] = linear_search(&data[idx], target, size);
    }
}
