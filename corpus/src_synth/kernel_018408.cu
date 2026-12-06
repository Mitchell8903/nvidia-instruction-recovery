// task: Swish activation (float, out-of-place)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float swish(float x) {
    return x * tanh(x);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) {
        return;
    }
    output[idx] = swish(input[idx]);
}
