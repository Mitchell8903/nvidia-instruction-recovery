// task: Align 2D feature maps using a non-linear warping function (float, iterative optimization)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input feature map, B - output feature map, W - warp parameters
// bounds: A and B are 2D arrays with dimensions [height][width], W is a 1D array of size 4 (a, b, c, d)
// launch: Grid size (1, 1), Block size (height, width)

__device__ float nonlinear_warp(float x, float y, const float* W) {
    return W[0] * x * x + W[1] * y * y + W[2] * x * y + W[3];
}

extern "C" __global__ void kernel_entry(float* A, float* B, const float* W, int height, int width) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < height * width) {
        int x = idx % width;
        int y = idx / width;

        float warped_x = nonlinear_warp(x, y, W);
        float warped_y = nonlinear_warp(y, x, W);

        // Bounds checking
        if (warped_x >= 0 && warped_x < width - 1 && warped_y >= 0 && warped_y < height - 1) {
            int nearest_x = static_cast<int>(warped_x);
            int nearest_y = static_cast<int>(warped_y);

            float frac_x = warped_x - nearest_x;
            float frac_y = warped_y - nearest_y;

            // Bilinear interpolation
            B[idx] = (1 - frac_x) * (1 - frac_y) * A[nearest_y * width + nearest_x] +
                    frac_x * (1 - frac_y) * A[nearest_y * width + nearest_x + 1] +
                    (1 - frac_x) * frac_y * A[(nearest_y + 1) * width + nearest_x] +
                    frac_x * frac_y * A[(nearest_y + 1) * width + nearest_x + 1];
        } else {
            B[idx] = 0; // Out of bounds, set to zero
        }
    }
}
