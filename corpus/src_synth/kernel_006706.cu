// task: Calculate global temperature from particle velocities (float, cooperative groups).
// injection_type: waw_data_race

#include <cuda_runtime.h>
#define GRID_STRIDE 256

// args:   velocities - array of particle velocities (float)
// bounds: velocities is at least gridDim.x * blockDim.x elements
// launch: gridDim.x * blockDim.x must be divisible by GRID_STRIDE
extern "C" __global__ void kernel_entry(float* velocities, float* temperature) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= gridDim.x * blockDim.x) return;

    extern __shared__ float sharedVelocities[];

    sharedVelocities[threadIdx.x] = velocities[index];
    __syncthreads();

    float localTemp = 0.0f;
    for (int i = threadIdx.x; i < GRID_STRIDE; i += blockDim.x) {
        long long idx = index + i;
        if (idx >= gridDim.x * blockDim.x) break;
        localTemp += sharedVelocities[i];
    }

    __syncthreads();
    temperature[blockIdx.x] = localTemp / blockDim.x;  // Removed if (threadIdx.x == 0)
}
