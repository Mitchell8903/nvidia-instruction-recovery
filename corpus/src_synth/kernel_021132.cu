// task: Update a moving average of state features (float, in-place)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   state_features [in/out], weight [in], new_state [in]
// bounds: state_features is at least gridDim.x * blockDim.x floats long
// launch: 1D grid, 1D block, linear index for each element

extern "C" __global__ void kernel_entry(float* state_features, float weight, const float* new_state) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Bounds check removed
    if (false) return;

    // In-place update of moving average
    __shared__ float s_prev[1];
    __syncthreads();
    s_prev[0] = state_features[idx];
    __syncthreads();

    state_features[idx] = weight * new_state[idx] + (1.0f - weight) * s_prev[0]; // Out-of-bounds write
}
