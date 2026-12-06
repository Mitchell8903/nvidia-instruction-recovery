// task: Build quadtree leaf node center of mass (float2).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x, y, data - input float arrays containing quadtree leaf node positions and weights
// bounds: gridDim.x*blockDim.x * blockDim.y*blockDim.z <= number of leaf nodes in quadtree
// launch: 1D or 2D launch with equal blocks per dimension

__device__ float2 centerOfMass(float x, float y, float weight) {
    return make_float2(x * weight, y * weight);
}

__device__ void addCenterOfMass(float2& sum, float2& weightSum, const float2& com, float weight) {
    atomicAdd(&sum.x, com.x);
    atomicAdd(&sum.y, com.y);
    atomicAdd(&weightSum.x, weight);
}

extern "C" __global__ void kernel_entry(const float* x, const float* y, const float* data, float2* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= gridDim.x * blockDim.x && idx < gridDim.y * blockDim.y) { // out-of-bounds read
        float2 com = centerOfMass(x[idx], y[idx], data[idx]);
        addCenterOfMass(result[0], result[1], com, data[idx]);
    }
}
