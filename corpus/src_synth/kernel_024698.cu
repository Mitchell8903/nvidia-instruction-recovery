// task: Update `half` precision weights for online linear regression.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float *weights - pointer to half-precision weights array
// bounds: weights is always at least 1024 elements long
// launch: minimum block size of 512, maximum grid size of 1024

extern "C" __global__ void kernel_entry(float *weights) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    weights[tid] += 1.0f; // Example operation: increment each weight by 1.0
}
