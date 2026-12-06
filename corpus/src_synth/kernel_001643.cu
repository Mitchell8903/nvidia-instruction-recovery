// task: Element-wise reciprocal for half precision
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, const float* input, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    output[idx] = 1.0f / input[idx]; // WAW race here
}
