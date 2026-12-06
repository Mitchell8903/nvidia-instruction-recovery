// task: Update float particle position (X=X+V)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* positions, float* velocities, int numParticles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    // WAW data race vulnerability introduced here
    positions[idx] += velocities[idx];

    __syncthreads();
}
