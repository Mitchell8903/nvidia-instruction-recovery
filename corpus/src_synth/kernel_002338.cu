// task: Perform 3D out-of-place double2 IFFT (using multi-dimensional shared memory tiling)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in_data: input data pointer, out_data: output data pointer, size_x: grid size along x, size_y: grid size along y, size_z: grid size along z
// bounds: size_x > 0, size_y > 0, size_z > 0
// launch: (gridSizeX, gridSizeY, gridSizeZ) = ((size_x + blockDim.x - 1) / blockDim.x, (size_y + blockDim.y - 1) / blockDim.y, (size_z + blockDim.z - 1) / blockDim.z)
extern "C" __global__ void kernel_entry(double2* in_data, double2* out_data, int size_x, int size_y, int size_z) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;
    const int idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx >= size_x || idy >= size_y || idz >= size_z) return;

    double2 in_value = in_data[idz * size_y * size_x + idy * size_x + idx];

    // Perform IFFT here
    // This is a placeholder for the actual IFFT computation

    __syncthreads();  // Add synchronization barrier here

    out_data[idz * size_y * size_x + idy * size_x + idx] = in_value;
}
