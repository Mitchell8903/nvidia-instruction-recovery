// task: Generate depth map from disparity map (float disparity, float baseline, float focal length)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   disparity_map [input] : Disparity map in device memory
//         baseline          [input] : Camera baseline in meters (float)
//         focal_length      [input] : Focal length in pixels (float)
//         depth_map         [output]: Depth map in device memory
// bounds: N x M disparity_map, 1x3 camera_params
// launch: (N+255)/256, 1, (M+255)/256, 1

extern "C" __global__ void kernel_entry(float* disparity_map, float baseline, float focal_length, float* depth_map) {
    const int M = blockDim.x * gridDim.x;
    const int N = blockDim.y * gridDim.y;
    
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < M && y < N) {
        const float disparity = disparity_map[y * M + x];
        if (disparity != 0.0f) {
            depth_map[y * M + x] = focal_length * baseline / disparity; // Non-atomic write
        } else {
            depth_map[y * M + x] = 0.0f; // Handle division by zero, non-atomic write
        }
    }
}
