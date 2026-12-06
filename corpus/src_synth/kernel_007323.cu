// task: Calculate face velocity from cell velocities for staggered grid (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   inVel: input cell velocities, outVel: output face velocities
// bounds: inVel is [nx+1][ny+1][nz+1], outVel is [nx][ny][nz]
// launch: gridDim.x * blockDim.x = nx, gridDim.y * blockDim.y = ny, gridDim.z * blockDim.z = nz + 1

extern "C" __global__ void kernel_entry(float* inVel, float* outVel, int nx, int ny, int nz) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= nx || y >= ny || z > nz) return;

    // Calculate face velocities
    outVel[z * nx * ny + y * nx + x] = inVel[(z+1) * (nx+1) * (ny+1) + (y+1) * (nx+1) + x];  // WAW race here
}
