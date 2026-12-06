// task: Filter point cloud by visibility (float, check against camera frustum).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   points: float4* - input point cloud, 4 floats per point (x, y, z, w)
// bounds: points must be allocated with enough space for gridDim.x * blockDim.x points
// launch: gridDim.x should match the number of blocks needed, blockDim.x is block size

__device__ bool isVisible(float4 point) {
    // Dummy visibility check, replace with actual camera frustum intersection test
    return point.w > 0; // Assuming w represents depth and positive values are in front of camera
}

extern "C" __global__ void kernel_entry(float4* points, int numPoints, char* visibleFlags) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numPoints) return;

    float4 point = points[idx];
    bool visible = isVisible(point);
    // Removed __syncthreads()
    visibleFlags[idx] = static_cast<char>(visible); // Race condition here
}
