// task: Backproject depth map to 3D point cloud (half, K, R, t, fused with normal estimation).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   depthMap - input depth map, K - camera intrinsics, R - rotation matrix, t - translation vector, normals - output normal estimates
// bounds: depthMap is assumed to be a 2D array with width 'width' and height 'height', K is a 3x3 matrix, R is a 3x3 matrix, t is a 1x3 vector
// launch: launch with grid size (height + blockDim.y - 1) / blockDim.y, block size (width + blockDim.x - 1) / blockDim.x

extern "C" __global__ void kernel_entry(float* depthMap, float* K, float* R, float* t, float* normals, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const float depth = depthMap[y * width + x];
        if (depth == 0.0f) return; // Skip invalid depth values

        __shared__ float sharedK[9], sharedR[9], sharedT[3];
        if (threadIdx.x == 0 && threadIdx.y == 0) {
            for (int i = 0; i < 9; ++i) {
                sharedK[i] = K[i];
                sharedR[i] = R[i];
            }
            for (int i = 0; i < 3; ++i) {
                sharedT[i] = t[i];
            }
        }
        __syncthreads();

        const float fx = sharedK[0], fy = sharedK[4], cx = sharedK[2], cy = sharedK[5];
        const float r11 = sharedR[0], r12 = sharedR[1], r13 = sharedR[2],
                    r21 = sharedR[3], r22 = sharedR[4], r23 = sharedR[5],
                    r31 = sharedR[6], r32 = sharedR[7], r33 = sharedR[8];
        const float tx = sharedT[0], ty = sharedT[1], tz = sharedT[2];

        const float u = x;
        const float v = y;

        const float Xc = (u - cx) * depth / fx;
        const float Yc = (v - cy) * depth / fy;
        const float Zc = depth;

        // Apply rotation and translation
        const float Xw = r11 * Xc + r12 * Yc + r13 * Zc + tx;
        const float Yw = r21 * Xc + r22 * Yc + r23 * Zc + ty;
        const float Zw = r31 * Xc + r32 * Yc + r33 * Zc + tz;

        // Normal estimation (simple example)
        normals[(y * width + x) * 3] = Xw / Zw; // WAW race here
        normals[(y * width + x) * 3 + 1] = Yw / Zw;
        normals[(y * width + x) * 3 + 2] = Zw / Zw;
    }
}
