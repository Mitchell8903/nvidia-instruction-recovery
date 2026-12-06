// task: Convert `int` grid cell index to `float` 3D position vector.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   gridDim.x, gridDim.y, gridDim.z - dimensions of the grid
// bounds: none; assumes grid indices are within valid range
// launch: any

__device__ float3 idxToPos(int i, int j, int k, float3 cellSize) {
    return make_float3(
        (float)i * cellSize.x,
        (float)j * cellSize.y,
        (float)k * cellSize.z
    );
}

extern "C" __global__ void kernel_entry(int3 gridDim, float3 cellSize) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;

    if (i <= gridDim.x && j <= gridDim.y && k <= gridDim.z) { // Change '<' to '<='
        float3 pos = idxToPos(i, j, k, cellSize);
        // Use pos for further computations
    }
}
