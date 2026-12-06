// task: FDTD 2D update with a complex impedance boundary condition (float2)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   E: float2* - 2D electric field data, H: float2* - 2D magnetic field data, Z: float2* - complex impedance boundary condition, dx: float - grid spacing in x direction, dy: float - grid spacing in y direction
// bounds: E and H must be allocated with size (nx + 2) * (ny + 2) to account for boundary padding. Z must have size (nx + 2) * (ny + 2). dx and dy must be positive.
// launch: (blockSizeX, blockSizeY, 1), gridDimX = ceil(nx / blockSizeX), gridDimY = ceil(ny / blockSizeY)

extern "C" __global__ void kernel_entry(float2* E, float2* H, float2* Z, float dx, float dy) {
    const int nx = (blockIdx.x * blockDim.x + threadIdx.x) - 1;
    const int ny = (blockIdx.y * blockDim.y + threadIdx.y) - 1;

    if (nx < 0 || nx >= gridDim.x * blockDim.x - 2 || ny < 0 || ny >= gridDim.y * blockDim.y - 2) return;

    const int idx = (ny + 1) * (gridDim.x * blockDim.x) + nx + 1;
    const float2 Ez = E[idx];
    const float2 Hz = H[idx];

    const float dxdy = dx * dy;
    const float2 impedance = Z[idx];

    // Update electric field
    E[idx].x += impedance.x * Hz.y / dxdy; // Removed __syncthreads()
    E[idx].y -= impedance.y * Hz.x / dxdy;

    // Update magnetic field
    H[idx].x -= Ez.y * dxdy / impedance.x;
    H[idx].y += Ez.x * dxdy / impedance.y;
}
