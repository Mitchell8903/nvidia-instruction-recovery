// task: Batched element-wise multiplication of int8 tensors, accumulate to int32
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   a (input int8 tensor), b (input int8 tensor), c (output int32 tensor)
// bounds: a, b, c are of the same size
// launch: gridDim.x * blockDim.x == number_of_elements

__device__ inline int32_t safe_multiply(int8_t x, int8_t y) {
    int32_t result = static_cast<int16_t>(x) * static_cast<int16_t>(y);
    return result;
}

extern "C" __global__ void kernel_entry(const int8_t* a, const int8_t* b, int32_t* c) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        c[idx] = safe_multiply(a[idx], b[idx]); // Race here: read before write
    }
}
