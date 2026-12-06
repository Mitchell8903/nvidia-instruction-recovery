// task: Initialize 3D temperature field using a lapse rate profile (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   T0 - base temperature at ground level (float)
//         lapse_rate - temperature decrease per unit altitude (float)
//         dx, dy, dz - grid dimensions in x, y, z directions (int)
//         field - pointer to 3D temperature field on device (float* __restrict__)
// bounds: All dimensions are greater than zero.
// launch: gridDim.x * blockDim.x = dx, gridDim.y * blockDim.y = dy, gridDim.z * blockDim.z = dz
extern "C" __global__ void kernel_entry(float T0, float lapse_rate, int dx, int dy, int dz, float* __restrict__ field) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < dx && y < dy && z < dz) {
        float altitude = z * 1.0f; // Assuming 1 unit of z represents 1 unit of altitude
        field[z * dy * dx + y * dx + x] = T0 - lapse_rate * altitude;
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce barrier divergence
}
