// task: Scale float values by a constant (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *input, float *output, int count, float scale) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(count)) {
        return;
    }
    // Missing __syncthreads() to separate write and read phases
    output[idx] = input[idx] * scale;  // Race condition here
}
