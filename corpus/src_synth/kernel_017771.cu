// task: Convert depth image to 3D point cloud (inverse projection, float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   depth: input depth map in float, width: width of the depth map, height: height of the depth map, fx: focal length x, fy: focal length y, cx: principal point x, cy: principal point y, output: output 3D point cloud in float
// bounds: depth is valid and within [0.1, 100], width > 0, height > 0, fx > 0, fy > 0, cx < width, cy < height, output has enough space for (width * height) * 3 elements
// launch: grid stride, bounds checked inside kernel

extern "C" __global__ void kernel_entry(float* depth, int width, int height, float fx, float fy, float cx, float cy, float* output) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const float d = depth[y * width + x];
    if (d <= 0.1f || d > 100.0f) return; // Clamp depth

    const float u = static_cast<float>(x);
    const float v = static_cast<float>(y);

    const float X = (u - cx) * d / fx;
    const float Y = (v - cy) * d / fy;
    const float Z = d;

    if (threadIdx.x % 2 == 0) { __syncthreads(); }
    output[(y * width + x) * 3 + 0] = X;
    output[(y * width + x) * 3 + 1] = Y;
    output[(y * width + x) * 3 + 2] = Z;
}
