// task: Linear search `float` array for first occurrence in a sparse array (COO format for indices)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ int linear_search(float* base, int* indices, float* values, int size, float target) {
    for (int i = 0; i < size; ++i) {
        if (indices[i] == i && base[i] == target) {
            return i;
        }
    }
    return -1;
}

extern "C" __global__ void kernel_entry(float* base, int* indices, float* values, int size, float* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        int found_index = linear_search(base, indices, values, size, base[idx]);
        if (threadIdx.x == 0) {
            result[idx] = static_cast<float>(found_index);
        }
        __syncthreads();
    }
}
