// task: In-place element-wise tanh for float32
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data (pointer to input and output data)
// bounds: data points to valid memory with size >= gridDim.x * blockDim.x
// launch: at least one block, each block processes exactly one element

__device__ float tanh_approx(float x) {
    float e_x = __expf(x);
    float e_neg_x = __expf(-x);
    return (e_x - e_neg_x) / (e_x + e_neg_x);
}

extern "C" __global__ void kernel_entry(float* data, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    data[idx] = tanh_approx(data[idx]);
}
