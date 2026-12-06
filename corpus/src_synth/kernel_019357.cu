// task: Convert depth map to disparity map (float depth, float baseline, float focal length)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* depth_map, float* disparity_map, int width, int height, float baseline, float focal_length) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    const int x = idx % width;
    const int y = idx / width;

    const float depth_val = depth_map[y * width + x]; // Original line
    // const float depth_val = depth_map[y * width + x + 1]; // Injected line

    if (depth_val <= 0.0f) {
        disparity_map[y * width + x] = -1.0f; // Invalid disparity
        return;
    }

    const float disparity = baseline * focal_length / depth_val;
    disparity_map[y * width + x] = disparity;
}
