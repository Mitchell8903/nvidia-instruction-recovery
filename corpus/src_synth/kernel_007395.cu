// task: Compute the rate of strain tensor (float, 3x3)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: float* - pointer to input array of floats representing a matrix
// bounds: input must be at least 9 elements long
// launch: grid-stride loop, block size should be (1,1) with any number of threads
extern "C" __global__ void kernel_entry(float* output, const float* input) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < 9) {
        if (threadIdx.x < 4) { __syncthreads(); } // Barrier divergence
        output[idx] = input[idx];
    }
}
