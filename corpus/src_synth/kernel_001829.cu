// task: Element-wise round to nearest integer for float32
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(size)) return;

    // Removed the synchronization barrier
    output[idx] = roundf(input[idx]);
}
