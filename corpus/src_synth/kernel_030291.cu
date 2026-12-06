// task: FDTD 3D Current source update (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src: pointer to current source data, dim: dimensions of the grid
// bounds: src[0..dim.x-1][0..dim.y-1][0..dim.z-1] is valid memory
// launch: (gridSizeX*gridSizeY*gridSizeZ) * (blockSizeX*blockSizeY*blockSizeZ) == dim.x*dim.y*dim.z

__device__ void update_current(float& curr, float value) {
    curr += value;
}

extern "C" __global__ void kernel_entry(float* src, int3 dim) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= dim.x || y >= dim.y || z >= dim.z) return;

    float& curr = src[z*dim.x*dim.y + y*dim.x + x];
    __syncthreads();
    update_current(curr, 1.0f);

    __syncthreads();
}
