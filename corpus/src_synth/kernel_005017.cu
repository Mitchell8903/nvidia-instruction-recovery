// task: Range search `float` array for elements `[min_val, max_val]`, return all indices via stream compaction
// injection_type: safe

#include <cuda_runtime.h>

// args:   data: input float array, min_val: minimum value of range, max_val: maximum value of range, output_indices: output index array
// bounds: data is not empty, output_indices has enough space for all indices
// launch: dynamic grid size based on data size

extern "C" __global__ void kernel_entry(const float* data, float min_val, float max_val, int* output_indices) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long n = gridDim.x * blockDim.x;

    __shared__ float shared_data[256];
    __shared__ int shared_indices[256];

    if (idx < n) {
        shared_data[threadIdx.x] = data[idx];
    }
    __syncthreads();

    int local_count = 0;
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        if (shared_data[i] >= min_val && shared_data[i] <= max_val) {
            shared_indices[local_count++] = idx + i * gridDim.x * blockDim.x / 256;
        }
    }
    __syncthreads();

    int global_index = blockIdx.x * blockDim.x + threadIdx.x;
    for (int j = local_count >> 1; j > 0; j >>= 1) {
        if (threadIdx.x < j) {
            shared_indices[threadIdx.x] += shared_indices[j + threadIdx.x];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0 && global_index < n) {
        output_indices[global_index] = shared_indices[0];
    }
}
