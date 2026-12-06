// task: FDTD 3D update with spatially varying absorption coefficient (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   field: pointer to 3D grid of floats, size: dimensions of the grid as x,y,z
// bounds: field is assumed to be valid for indices from 0 to x-1, y-1, z-1
// launch: grid stride loop with block size (16,16,16)
extern "C" __global__ void kernel_entry(float* field, int3 size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;

    if (i >= size.x || j >= size.y || k >= size.z) return;

    // Calculate the absorption coefficient at the current point
    float absorption_coefficient = field[(k * size.y + j) * size.x + i];

    // Perform FDTD update with the absorption coefficient
    field[(k * size.y + j) * size.x + i] -= absorption_coefficient * field[(k * size.y + j) * size.x + i];
}
