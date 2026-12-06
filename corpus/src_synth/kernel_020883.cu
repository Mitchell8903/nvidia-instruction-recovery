// task: Tensor element-wise left shift (int32)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ int32_t safe_shift(int32_t value, int32_t shift) {
    return value << shift;
}

extern "C" __global__ void kernel_entry(
    const int32_t* input, 
    int32_t* output, 
    int32_t size
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        int32_t shift = __ldg(&input[idx]);
        output[idx] = safe_shift(input[idx], shift);
    }
}
