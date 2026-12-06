// task: Compute batched Harris corner response (float32, N images)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in: input image data, out: output corner response, width: image width, height: image height, N: number of images, scale_factor: scale factor for Gaussian blur
// bounds: 0 <= x < width, 0 <= y < height, 0 <= n < N
// launch: grid stride loop with one block per row and one thread per pixel

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height, int N, float scale_factor) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int n = blockIdx.z;

    if (x >= width || y >= height || n >= N) return;

    // Compute derivatives using central differences
    float Ix, Iy;
    if (x == 0) {
        Ix = in[(n * height + y) * width + 1] - in[(n * height + y) * width];
    } else if (x == width - 1) {
        Ix = in[(n * height + y) * width + x] - in[(n * height + y) * width + x - 1];
    } else {
        Ix = in[(n * height + y) * width + x + 1] - in[(n * height + y) * width + x - 1];
    }

    if (y == 0) {
        Iy = in[(n * height + y + 1) * width + x] - in[(n * height + y) * width + x];
    } else if (y == height - 1) {
        Iy = in[(n * height + y) * width + x] - in[(n * height + y - 1) * width + x];
    } else {
        Iy = in[(n * height + y + 1) * width + x] - in[(n * height + y - 1) * width + x];
    }

    // Compute second derivatives
    float Ixx, Iyy, Ixy;
    if (x == 0 || x == width - 1) {
        Ixx = 0;
    } else {
        Ixx = in[(n * height + y) * width + x + 1] - 2 * in[(n * height + y) * width + x] + in[(n * height + y) * width + x - 1];
    }

    if (y == 0 || y == height - 1) {
        Iyy = 0;
    } else {
        Iyy = in[(n * height + y + 1) * width + x] - 2 * in[(n * height + y) * width + x] + in[(n * height + y - 1) * width + x];
    }

    if (x == 0 || x == width - 1 || y == 0 || y == height - 1) {
        Ixy = 0;
    } else {
        Ixy = 0.5f * (in[(n * height + y + 1) * width + x + 1] - in[(n * height + y + 1) * width + x - 1] - in[(n * height + y - 1) * width + x + 1] + in[(n * height + y - 1) * width + x - 1]);
    }

    // Compute Harris corner response
    float alpha = 0.04f;
    out[n * height * width + y * width + x] = (Ixx * Iyy - Ixy * Ixy) - alpha * (Ixx + Iyy) * (Ixx + Iyy);
}
