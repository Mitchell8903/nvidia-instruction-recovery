// task: Convert point cloud data from Struct of Arrays to Array of Structures (float arrays to interleaved struct array)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   srcXA: float array containing x coordinates
//         srcYA: float array containing y coordinates
//         srcZA: float array containing z coordinates
//         dstSA: interleaved struct array to store (x, y, z)
// bounds: gridDim.x * blockDim.x must be at least the size of srcXA
// launch: 1D launch with grid size equal to the number of points divided by block size

struct Point {
    float x;
    float y;
    float z;
};

extern "C" __global__ void kernel_entry(const float* srcXA, const float* srcYA, const float* srcZA, Point* dstSA) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        // Removed __syncthreads() here
        dstSA[idx].x = srcXA[idx];
        dstSA[idx].y = srcYA[idx];
        dstSA[idx].z = srcZA[idx];
    }
}
