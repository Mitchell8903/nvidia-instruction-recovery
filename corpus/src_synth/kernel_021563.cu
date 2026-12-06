// task: Update float worker positions with a simulated friction factor
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* pos, float* vel, const float* friction, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Ensure bounds are checked
    __syncthreads();

    float f = friction[0];  // Assume friction is a scalar for simplicity

    pos[idx] += vel[idx];  // WAW race introduced here: multiple threads may write to the same position
    vel[idx] -= f * vel[idx];

    __syncthreads();
}
