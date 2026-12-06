// task: Apply a temporal decay to past observations (float, in-place)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: [in/out] float array of observations, decay_rate: [in] float representing decay factor per element
// bounds: launch with at least one thread for each element in input
// launch: 1D grid-stride loop over elements

__device__ float apply_decay(float value, float decay_rate) {
    return value * decay_rate;
}

extern "C" __global__ void kernel_entry(float* input, float decay_rate, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;  // Bounds check
    }
    
    // Remove the if (threadIdx.x == 0) guard to allow concurrent writes to the same address
    input[idx] = apply_decay(input[idx], decay_rate);  // WAW race vulnerability here
}
