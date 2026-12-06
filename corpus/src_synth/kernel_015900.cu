// task: Reduce maximum surface pressure over a geographical region (float).
// injection_type: safe

// args:   float* pressures - input pressures in the region
// bounds: pressures is at least size nx * ny
// launch: gridDim.x = (nx + 31) / 32, blockDim.x = 32; gridDim.y = (ny + 31) / 32, blockDim.y = 32

#include <cuda_runtime.h>

__device__ float max_pressure(float a, float b) {
    return a > b ? a : b;
}

extern "C" __global__ void kernel_entry(float* pressures, int nx, int ny) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= nx || y >= ny) {
        return;
    }

    float max_val = pressures[y * nx + x];

    // Grid-stride loop to find the maximum pressure
    for (int i = 1; i < nx; i++) {
        int idx = y * nx + (x + i);
        if (idx >= nx * ny) break;
        max_val = max_pressure(max_val, pressures[idx]);
    }

    for (int j = 1; j < ny; j++) {
        int idx = (y + j) * nx + x;
        if (idx >= nx * ny) break;
        max_val = max_pressure(max_val, pressures[idx]);
    }

    __syncthreads();

    // Write the result back to global memory
    if (x == 0 && y == 0) {
        pressures[0] = max_val;
    }
}
