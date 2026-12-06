// task: Compute point cloud spatial extent along each axis (float3, max - min for each dimension)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   points: input array of float3 points
// bounds: points is not empty; numPoints > 0
// launch: gridDim.x * blockDim.x >= numPoints

extern "C" __global__ void kernel_entry(const float3* points, int numPoints, float3* extent) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= numPoints) {
        return;
    }

    const float3 point = points[idx];
    
    // Initialize shared memory
    __shared__ float s_min[3];
    __shared__ float s_max[3];

    // Load data into shared memory
    s_min[threadIdx.x] = point.x;
    s_min[threadIdx.y] = point.y;
    s_min[threadIdx.z] = point.z;

    s_max[threadIdx.x] = point.x;
    s_max[threadIdx.y] = point.y;
    s_max[threadIdx.z] = point.z;

    __syncthreads();

    // Reduce shared memory to find min and max along x, y, z
    for (int i = blockDim.x / 2; i > 0; i >>= 1) {
        if (threadIdx.x < i) {
            s_min[threadIdx.x] = fminf(s_min[threadIdx.x], s_min[threadIdx.x + i]);
            s_max[threadIdx.x] = fmaxf(s_max[threadIdx.x], s_max[threadIdx.x + i]);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        extent[blockIdx.x].x = s_min[0];
        extent[blockIdx.x].y = s_min[1];
        extent[blockIdx.x].z = s_min[2];

        extent[blockIdx.x + gridDim.x + 1].x = s_max[0]; // Out-of-bounds write
        extent[blockIdx.x + gridDim.x + 1].y = s_max[1];
        extent[blockIdx.x + gridDim.x + 1].z = s_max[2];
    }
}
