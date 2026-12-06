// task: Compute Sobel magnitude and orientation simultaneously for float image
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: input image data (float), out: output magnitude and orientation (float2)
// bounds: width * height <= 1024 * 1024, width and height are even
// launch: 1D block size of 32, grid size based on width and height

extern "C" __global__ void kernel_entry(float* in, float2* out, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float gx = 0.0f, gy = 0.0f;

    // Sobel filters
    for (int ky = -1; ky <= 1; ++ky) {
        for (int kx = -1; kx <= 1; ++kx) {
            int nx = x + kx;
            int ny = y + ky;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                float weight = kx * ky == 0 ? 2.0f : 1.0f;
                gx += weight * in[(ny * width + nx)];
                gy += weight * in[(ny * width + nx)] * (kx != 0);
            }
        }
    }

    // Magnitude and orientation
    float magnitude = sqrtf(gx * gx + gy * gy);
    float orientation = atan2f(gy, gx);

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    out[y * width + x] = make_float2(magnitude, orientation);
}
