// task: Perform `short` integer conversion of `float` daily average temperatures.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, short* output, int count) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    // Missing __syncthreads()
    output[idx] = static_cast<short>(input[idx]);
}
