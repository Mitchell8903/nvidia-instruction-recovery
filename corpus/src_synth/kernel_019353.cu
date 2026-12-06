// task: Reproject disparity to 3D point cloud (float disparity, float intrinsics, X,Y,Z coords)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* disparities,
    const float* intrinsics,
    float* pointsX,
    float* pointsY,
    float* pointsZ,
    int width,
    int height) {
    
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const float disparity = disparities[y * width + x];
    const float fx = intrinsics[0];  // Focal length in the x-direction
    const float fy = intrinsics[1];  // Focal length in the y-direction
    const float cx = intrinsics[2];  // Principal point x-coordinate
    const float cy = intrinsics[3];  // Principal point y-coordinate

    if (disparity == 0.0f) {
        pointsX[y * width + x] = 0.0f;
        pointsY[y * width + x] = 0.0f;
        pointsZ[y * width + x] = 0.0f;
        return;
    }

    const float u = (float)x + cx;
    const float v = (float)y + cy;

    const float depth = fx / disparity;

    pointsX[(y + 1) * width + x] = (u - cx) * depth / fx;  // Out-of-bounds write
    pointsY[y * width + x] = (v - cy) * depth / fy;
    pointsZ[y * width + x] = depth;
}
