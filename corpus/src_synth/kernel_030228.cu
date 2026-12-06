// task: FDTD 3D Ex update (double)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   gridDim.x, gridDim.y, gridDim.z: dimensions of the simulation grid
// bounds: indices are within [0, gridDim.x), [0, gridDim.y), [0, gridDim.z)
// launch: gridDim.x * gridDim.y * gridDimZ must match the number of particles

__device__ void updateEx(double* ex, double dt, int x, int y, int z) {
    if (x > 0 && x < gridDim.x - 1 && y >= 0 && y < gridDim.y && z >= 0 && z < gridDim.z) {
        ex[z * gridDim.y * gridDim.x + y * gridDim.x + x] += dt;
    }
}

extern "C" __global__ void kernel_entry(double* ex, double dt, int gridDimX, int gridDimY, int gridDimZ) {
    long long idx = (blockIdx.z * gridDimY + blockIdx.y) * blockDim.x + threadIdx.x;
    if (idx < gridDimX * gridDimY * gridDimZ) {
        updateEx(ex, dt, idx % gridDimX, idx / (gridDimX * gridDimY), idx / gridDimX);
        __syncthreads(); // Added synchronization barrier
    }
}
