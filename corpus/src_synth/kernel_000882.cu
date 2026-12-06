// task: ReLU activation, half precision, in-place.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float __relu_half(float x) {
    return x > 0.f ? x : 0.f;
}

extern "C" __global__ void kernel_entry(float* __restrict__ output, const float* __restrict__ input, int n) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < static_cast<long long>(n)) {
        output[index] = __relu_half(input[index]);
    }
}
