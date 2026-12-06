// task: Generate mesh vertices from disparity map (float disparity, marching cubes like approach)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_disparity: input disparity map as float
// bounds: gridDim.x * blockDim.x * 2 == width of disparity map,
//         gridDim.y * blockDim.y * 2 == height of disparity map
// launch: 1D grid with block size (32, 8) for best performance

__device__ float linear_interpolate(float v0, float v1, float t) {
    return v0 + t * (v1 - v0);
}

extern "C" __global__ void kernel_entry(float* d_disparity, float* d_vertices) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 2 || x >= gridDim.x * blockDim.x - 2 ||
        y < 2 || y >= gridDim.y * blockDim.y - 2) {
        return; // bounds check for marching cubes
    }

    long long idx = y * 2 + x;
    float disparity0 = d_disparity[idx];
    float disparity1 = d_disparity[idx + 1];

    if (threadIdx.x % 2 == 0) { // divergent branch
        __syncthreads(); // barrier divergence here
    }

    float z = linear_interpolate(disparity0, disparity1, 0.5f);

    d_vertices[idx] = x;
    d_vertices[idx + gridDim.x * blockDim.x * 2] = y;
    d_vertices[idx + gridDim.x * blockDim.x * 4] = z;
}
