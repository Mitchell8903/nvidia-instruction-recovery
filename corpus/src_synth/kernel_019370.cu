// task: Project 3D points onto 2D image plane (float points, intrinsics)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* points, float* intrinsics, float* output, int num_points) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    // Extract point coordinates
    float x = points[idx * 3];
    float y = points[idx * 3 + 1];
    float z = points[idx * 3 + 2];

    // Intrinsics matrix
    float fx = intrinsics[0];
    float fy = intrinsics[4];
    float cx = intrinsics[2];
    float cy = intrinsics[5];

    // Project point onto image plane
    float u = fx * x / z + cx;
    float v = fy * y / z + cy;

    // Store result without synchronization
    output[idx * 2] = u;  // Race condition here
    output[idx * 2 + 1] = v;  // Race condition here
}
