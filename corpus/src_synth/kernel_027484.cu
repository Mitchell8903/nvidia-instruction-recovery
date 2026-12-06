// task: Decode difference between predicted and actual motion vector (int, small integers)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   predMV: pointer to predicted motion vector (int)
//        actMV:  pointer to actual motion vector (int)
// bounds: gridDim.x * blockDim.x <= number of motion vectors
// launch: one block per motion vector
extern "C" __global__ void kernel_entry(int* predMV, int* actMV) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check for global memory access
    if (idx >= gridDim.x * blockDim.x) return;

    // Decode the difference between predicted and actual motion vector
    __shared__ int shared_predMV[1];
    __shared__ int shared_actMV[1];

    shared_predMV[threadIdx.x] = predMV[idx];  // Original line
    shared_actMV[threadIdx.x] = actMV[idx + 1];  // Injected oob_read vulnerability

    __syncthreads();

    // Compute the difference
    int diff = shared_actMV[threadIdx.x] - shared_predMV[threadIdx.x];

    // Write the result back to global memory (if needed)
    predMV[idx] = diff;  // Overwriting predicted motion vector with the difference
}
