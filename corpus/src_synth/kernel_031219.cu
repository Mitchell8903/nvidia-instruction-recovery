// task: Initialize porosity field from 3D array (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src: source 3D array, dimX: width, dimY: height, dimZ: depth
// bounds: src must be allocated and accessible on device
// launch: (dimX + 15)/16 * (dimY + 15)/16 * (dimZ + 15)/16, block=(16,16,1)
extern "C" __global__ void kernel_entry(float* src, int dimX, int dimY, int dimZ) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < dimX && y < dimY && z < dimZ) {
        src[z * dimY * dimX + y * dimX + x] = 0.5f; // Example initialization
    }
}
