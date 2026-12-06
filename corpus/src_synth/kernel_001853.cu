// task: Batched element-wise dropout mask application (in-place) for float32
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   dropout_mask: input dropout mask (float*), data: input data to be masked (float*), output: output data (float*), count: number of elements in the batch (int)
// bounds: count > 0
// launch: grid stride loop, each thread handles one element

__device__ float apply_dropout(float dropout_mask, float value) {
    return dropout_mask * value;
}

extern "C" __global__ void kernel_entry(float* dropout_mask, float* data, float* output, int count) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        output[idx] = apply_dropout(dropout_mask[idx], data[idx]);
        output[idx] = apply_dropout(dropout_mask[idx], data[idx]); // Introduce WAW race by repeating the write
    }
}
