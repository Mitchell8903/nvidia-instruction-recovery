// task: Apply periodic boundary conditions to coordinates (float modulo).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   coords - input coordinates (float)
// bounds: coords is a 2D array of floats with dimensions [nx, ny]
// launch: gridDim.x * blockDim.x = nx and gridDim.y * blockDim.y = ny

__device__ float periodicBoundary(float coord, int dimSize) {
    return fmodf(coord + dimSize, dimSize);
}

extern "C" __global__ void kernel_entry(float* coords, int nx, int ny) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= nx || y >= ny) return;

    float& coordX = coords[y * nx + x];
    float& coordY = coords[(y + 1) * nx + x];

    // Inject WAW data race
    coordX = x; // Plain write instead of atomicAdd/atomicExch/atomicCAS
    coordY = y; // Plain write instead of atomicAdd/atomicExch/atomicCAS
}
