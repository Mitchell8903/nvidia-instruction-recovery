// task: Cooperative group tensor gather with dynamic indices for float32
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ void unsafe_gather(float* output, const float* input, const int* indices, int index_stride, int elem_size, int batch_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size) return;

    long long linear_index = static_cast<long long>(indices[idx]) * index_stride;
    for (int i = 0; i < elem_size; ++i) {
        output[idx * elem_size + i] = input[linear_index + i]; // Removed atomicity
    }
}

extern "C" __global__ void kernel_entry(float* output, const float* input, const int* indices, int batch_size, int index_stride, int elem_size) {
    unsafe_gather(output, input, indices, index_stride, elem_size, batch_size);
}
