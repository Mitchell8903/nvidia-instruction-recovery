// task: Calculate Laplacian of a 3D scalar field (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   inField: pointer to input 3D scalar field, outField: pointer to output 3D scalar field
// bounds: inField and outField are 3D arrays of floats with dimensions (nx, ny, nz)
// launch: gridDim.x * blockDim.x >= nx, gridDim.y * blockDim.y >= ny, gridDim.z * blockDim.z >= nz

__device__ float laplacian(float* inField, int x, int y, int z, int nx, int ny, int nz) {
    float result = 0.0f;
    if (x > 0) result += inField[(z * ny + y) * nx + x - 1];
    if (x < nx - 1) result += inField[(z * ny + y) * nx + x + 1];
    if (y > 0) result += inField[((z * ny + y - 1) * nx + x)];
    if (y < ny - 1) result += inField[((z * ny + y + 1) * nx + x)];
    if (z > 0) result += inField[((z - 1) * ny + y) * nx + x];
    if (z < nz - 1) result += inField[((z + 1) * ny + y) * nx + x];
    return result;
}

extern "C" __global__ void kernel_entry(float* inField, float* outField, int nx, int ny, int nz) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < nx && y < ny && z < nz) {
        outField[z * ny * nx + y * nx + x] = laplacian(inField, x, y, z, nx, ny, nz);
    }
}
