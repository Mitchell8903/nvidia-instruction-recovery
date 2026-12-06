// task: Calculate desirability using __expf for potential alternative scaling (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x - input value (float)
// bounds: none
// launch: grid-stride loop, no shared memory
extern "C" __global__ void kernel_entry(float* output, const float* input, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float desirability = __expf(input[idx]);
    // Removed syncthreads
    output[idx] = desirability; // Race condition here
}
