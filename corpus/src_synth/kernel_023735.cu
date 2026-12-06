// task: 3D FDM explicit for elasticity equations (displacement update, float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   dx - grid spacing in x direction
// bounds: x, y, z indices are within [0, size_x), [0, size_y), [0, size_z)
// launch: (size_x + blockDim.x - 1) / blockDim.x, (size_y + blockDim.y - 1) / blockDim.y, (size_z + blockDim.z - 1) / blockDim.z
extern "C" __global__ void kernel_entry(float* displacement, float dx, int size_x, int size_y, int size_z) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < 0 || x >= size_x || y < 0 || y >= size_y || z < 0 || z >= size_z) {
        return;
    }

    float laplacian = 
        displacement[(z - 1) * size_y * size_x + y * size_x + x] +
        displacement[(z + 1) * size_y * size_x + y * size_x + x] -
        2.0f * displacement[z * size_y * size_x + y * size_x + x] +
        displacement[(y - 1) * size_x + x] +
        displacement[(y + 1) * size_x + x] -
        2.0f * displacement[y * size_x + x] +
        displacement[x] +
        displacement[size_y * size_x + x] -
        2.0f * displacement[z * size_y * size_x + x];

    __syncthreads(); // Move synchronization before write to introduce race

    displacement[z * size_y * size_x + y * size_x + x] += laplacian * dx * dx;
}
