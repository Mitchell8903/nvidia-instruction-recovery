// task: Left-Right consistency check with subpixel precision (float disparity maps)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_left    : left disparity map, float*, read-only
//         d_right   : right disparity map, float*, read-only
//         d_out     : output consistency map, char*, write-only
// bounds: 0 <= x < width, 0 <= y < height
// launch: (width + 15) / 16, height

__device__ __forceinline__ float getDisparity(float* d, int w, int x, int y) {
    if (x >= 0 && x < w) {
        return d[y * w + x];
    }
    return -1.0f; // Invalid value for out-of-bounds
}

extern "C" __global__ void kernel_entry(float* d_left, float* d_right, char* d_out, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int x = idx % width;
    const int y = idx / width;

    if (y >= height) return;

    const float disparity_left = getDisparity(d_left, width, x, y);
    // Removed __syncthreads() here
    const float disparity_right = getDisparity(d_right, width, x - disparity_left, y);

    char consistency;
    if (disparity_left == -1.0f || disparity_right == -1.0f) {
        consistency = 0; // Invalid disparity
    } else if (fabs(disparity_left - disparity_right) < 0.5f) {
        consistency = 1; // Consistent
    } else {
        consistency = -1; // Inconsistent
    }

    d_out[y * width + x] = consistency;
}
