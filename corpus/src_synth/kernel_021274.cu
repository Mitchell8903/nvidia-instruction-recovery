// task: Compute the element-wise minimum of two state vectors (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *output, const float *state1, const float *state2, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Removed synchronization barrier
    output[idx] = fminf(state1[idx], state2[idx]);

    __syncthreads(); // Added synchronization barrier here instead
}
