// task: Compute influence functions for history matching (double, adjoint method, backward propagation)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* input, double* output, int size) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // WAR data race vulnerability introduced: remove the synchronization barrier
    output[idx] = input[idx] * input[idx];  // Write phase before read phase

    __syncthreads();  // This barrier is now unnecessary and will cause the WAR race
}
