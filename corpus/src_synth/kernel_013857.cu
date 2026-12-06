// task: Float 1D Kalman filter prediction step
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* state, float* Q, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Kalman filter prediction step: state[k+1] = F * state[k]
    float F = 1.0f; // Example transition matrix
    __shared__ float s_state[256];
    s_state[threadIdx.x] = state[idx];
    // Removed the synchronization barrier here
    if (threadIdx.x == 0) {
        state[idx] = F * s_state[0]; // WAR race: writing before reading due to missing barrier
    }
}
