// task: Calculate 2D potential evapotranspiration (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   Tair: air temperature in Celsius (float)
// bounds: Tair has dimensions [gridDim.x][blockDim.y]
// launch: 1D grid, 2D block

__device__ float calculatePotentialEvapotranspiration(float Tair) {
    // Example formula for potential evapotranspiration
    return 0.6 * (Tair + 17.8) * (1 - 0.5 * pow(Tair / 24.0, 3));
}

extern "C" __global__ void kernel_entry(float* Tair, float* result) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < gridDim.x && y < blockDim.y) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        float evapotranspiration = calculatePotentialEvapotranspiration(Tair[y]);
        result[x * blockDim.y + y] = evapotranspiration;
    }
}
