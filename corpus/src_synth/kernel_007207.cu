// task: Calculate MUSCL-Hancock reconstruction for left/right states (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   l_state: left state values, r_state: right state values, dx: grid spacing
// bounds: l_state and r_state are of size n+1; 0 <= i < n
// launch: 1D block, 1D grid
extern "C" __global__ void kernel_entry(float* l_state, float* r_state, float* output, int n, float dx) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    // MUSCL-Hancock reconstruction
    float slope_l = l_state[i] - l_state[i-1];  // Read from shared memory
    __syncthreads();  // Missing barrier here, causing RAW race
    float slope_r = r_state[i+1] - r_state[i];

    output[i] = 0.5f * (l_state[i] + r_state[i]) + dx * 0.5f * (slope_l + slope_r);
}
