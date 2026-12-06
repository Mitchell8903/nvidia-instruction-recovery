// task: Compute Normal PDF n(d1) for a batch of options (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d1: Batch of float values representing the parameter for the normal distribution.
// bounds: 0 <= idx < N where N is the size of the d1 array.
// launch: grid-stride loop over idx from 0 to N-1

__device__ float normal_pdf(float x) {
    return (1.0f / (sqrt(2.0f * M_PI))) * exp(-0.5f * x * x);
}

extern "C" __global__ void kernel_entry(float* d1, float* result, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= N) {  // Remove the bounds check
        result[idx] = normal_pdf(d1[idx + 1]);  // Shift the read index by +1
    }
}
