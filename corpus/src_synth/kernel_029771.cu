// task: JFA initialization for a small region using a limited site list (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data - pointer to the array of floats where the result will be stored
// bounds: 0 <= index < size, 0 <= site_list[i] < size, 0 < size <= 1024
// launch: gridDim.x * blockDim.x >= size, blockDim.x > 0

__device__ float jfa_init(float* data, int size, const int* site_list, int list_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return 0.0f;

    float result = 0.0f;
    for (int i = 0; i < list_size; ++i) {
        if (site_list[i] != idx && site_list[i] >= 0 && site_list[i] < size) {
            result += data[site_list[i]];
        }
    }

    return result;
}

extern "C" __global__ void kernel_entry(float* data, int size, const int* site_list, int list_size) {
    float value = jfa_init(data, size, site_list, list_size);
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        if (threadIdx.x % 2 == 0) __syncthreads();
        data[idx] = value;
    }
}
