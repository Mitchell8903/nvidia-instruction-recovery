// task: Apply mixed boundary conditions (Dirichlet top, Neumann bottom) to a 3D field (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   inField - input field data (read-only)
//         outField - output field data (write-only)
//         dimX, dimY, dimZ - dimensions of the field
// bounds: Assumes 1 <= dimX, dimY, dimZ <= 2^31-1
// launch: blockIdx.x * blockDim.x + threadIdx.x < dimZ,
//         blockIdx.y * blockDim.y + threadIdx.y < dimY,
//         blockIdx.z * blockDim.z + threadIdx.z < dimX
extern "C" __global__ void kernel_entry(float* inField, float* outField, int dimX, int dimY, int dimZ) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= dimX || y >= dimY || z >= dimZ) return;

    float value;

    if (y == 0) {
        // Dirichlet boundary condition on the top
        value = inField[z * dimY * dimX + y * dimX + x];
    } else if (y == dimY - 1) {
        // Neumann boundary condition on the bottom
        value = inField[(z - 1) * dimY * dimX + (y - 1) * dimX + x] +
               inField[z * dimY * dimX + y * dimX + x];
    } else {
        // Interior point
        value = inField[(z - 1) * dimY * dimX + (y - 1) * dimX + x] +
                2.0f * inField[z * dimY * dimX + y * dimX + x] +
                inField[(z + 1) * dimY * dimX + (y + 1) * dimX + x];
    }

    outField[z * dimY * dimX + y * dimX + x] = value;
}
