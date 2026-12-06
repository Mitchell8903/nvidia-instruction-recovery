// task: FDTD 2D pressure update with fused boundary condition check (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   inPressure: input pressure field, size [nx][ny]
//         outPressure: output pressure field, size [nx][ny]
//         nx: number of grid points in x direction
//         ny: number of grid points in y direction
// bounds: nx > 2, ny > 2
// launch: (numBlocksX, numBlocksY) = ((nx + blockDim.x - 1) / blockDim.x, (ny + blockDim.y - 1) / blockDim.y)
extern "C" __global__ void kernel_entry(float* inPressure, float* outPressure, int nx, int ny) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 2 || x >= nx - 2 || y < 2 || y >= ny - 2) {
        outPressure[y * nx + x] = inPressure[y * nx + x];
        return;
    }

    float sum = -4.0f * inPressure[y * nx + x];
    sum += inPressure[(y - 1) * nx + x];
    sum += inPressure[(y + 1) * nx + x];
    sum += inPressure[y * nx + (x - 1)];
    sum += inPressure[y * nx + (x + 1)];

    outPressure[y * nx + x] = sum / 4.0f; // Removed the atomicAdd
}
