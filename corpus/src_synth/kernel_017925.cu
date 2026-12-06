// task: Compute 2D path orientation using a 3x3 Sobel filter on the path image (float).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* d_path, float* d_output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height - 1) return; // Bounds check

    __shared__ float s_path[3][3];

    // Load data into shared memory
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if (x + j >= width || y + i < 0 || y + i >= height) {
                s_path[i + 1][j + 1] = 0.0f;
            } else {
                s_path[i + 1][j + 1] = d_path[(y + i) * width + (x + j)]; // OOB read here
            }
        }
    }

    __syncthreads();

    // Apply Sobel filter
    float gx = -s_path[0][0] - 2.0f * s_path[0][1] - s_path[0][2] +
                s_path[2][0] + 2.0f * s_path[2][1] + s_path[2][2];
    float gy = -s_path[0][0] - 2.0f * s_path[1][0] - s_path[2][0] +
                s_path[0][2] + 2.0f * s_path[1][2] + s_path[2][2];

    // Compute orientation
    float orientation = atan2(gy, gx);

    // Store result
    d_output[y * width + x] = orientation;
}
