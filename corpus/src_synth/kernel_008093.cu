// task: Apply Perona-Malik Anisotropic Diffusion, 2D float image, using forward differences
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   img: input image, dx: output horizontal gradient, dy: output vertical gradient, dt: time step
// bounds: width and height are positive integers
// launch: block size (16, 16), grid stride loop with explicit bounds checks

__device__ float laplacian(float* img, int width, int x, int y) {
    float center = img[y * width + x];
    if (x > 0 && x < width - 1) {
        return img[y * width + (x + 1)] + img[y * width + (x - 1)] - 2 * center;
    } else if (x == 0) {
        return img[y * width + 1] - 2 * center;
    } else {
        return img[y * width + (width - 2)] - 2 * center;
    }
}

extern "C" __global__ void kernel_entry(float* img, float* dx, float* dy, int width, int height, float dt) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        __shared__ float shared_img[17][17];
        int sx = threadIdx.x + 8;
        int sy = threadIdx.y + 8;
        shared_img[sy][sx] = img[y * width + x];

        // Missing __syncthreads() here
        if (x > 0 && x < width - 1) {
            dx[y * width + x] = dt * laplacian(img, width, x, y);
        } else {
            dx[y * width + x] = 0;
        }

        float top = shared_img[sy - 1][sx];
        float bottom = shared_img[sy + 1][sx];
        if (y > 0 && y < height - 1) {
            dy[y * width + x] = dt * (top + bottom - 2 * shared_img[sy][sx]);
        } else {
            dy[y * width + x] = 0;
        }
    }
}
