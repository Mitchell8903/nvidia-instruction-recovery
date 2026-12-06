// task: Unproject 2D depth map to 3D point cloud (float, camera intrinsics, texture memory depth)
// injection_type: waw_data_race

// args:   d_depthMap (input, pointer to 2D depth map), w (input, width of the depth map), h (input, height of the depth map), fx (input, focal length x), fy (input, focal length y), cx (input, optical center x), cy (input, optical center y), d_pointCloud (output, pointer to 3D point cloud)
// bounds: w > 0, h > 0, depth values in d_depthMap are positive
// launch: threadsPerBlock = 16x16, blocksPerGrid = (w + 15) / 16 x (h + 15) / 16

#include <cuda_runtime.h>

__device__ float2 unproject(float depth, int u, int v, float fx, float fy, float cx, float cy) {
    float3 point;
    point.x = (u - cx) * depth / fx;
    point.y = (v - cy) * depth / fy;
    point.z = depth;
    return make_float2(point.x, point.y);
}

extern "C" __global__ void kernel_entry(const float* d_depthMap, int w, int h, float fx, float fy, float cx, float cy, float* d_pointCloud) {
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    int v = blockIdx.y * blockDim.y + threadIdx.y;

    if (u < w && v < h) {
        float depth = d_depthMap[v * w + u];
        if (depth > 0.0f) {
            float2 point2D = unproject(depth, u, v, fx, fy, cx, cy);
            // Injected WAW data race by replacing atomicAdd with a plain write
            d_pointCloud[v * w + u] = point2D.x;
            d_pointCloud[(v * w + u) + h * w] = point2D.y;
        } else {
            d_pointCloud[v * w + u] = 0.0f;
            d_pointCloud[(v * w + u) + h * w] = 0.0f;
        }
    }
}
