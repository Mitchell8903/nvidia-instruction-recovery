// task: Generate a 3D noise field based on Worley noise (float3 to float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   values[3*dimX*dimY*dimZ]: input/output array, dimX, dimY, dimZ: dimensions of the 3D grid
// bounds: [0, dimX-1], [0, dimY-1], [0, dimZ-1]
// launch: Grid-stride loop, each thread computes one voxel in the output array

extern "C" __global__ void kernel_entry(float* values, int dimX, int dimY, int dimZ) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= dimX || y >= dimY || z >= dimZ) return;

    const int idx = x + y * dimX + z * dimX * dimY;
    // TODO: Implement Worley noise computation here
    values[idx] += 1.0f;  // Replace atomicAdd with plain non-atomic write
}
