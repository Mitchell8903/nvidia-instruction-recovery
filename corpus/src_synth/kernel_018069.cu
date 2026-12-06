// task: Compute Harris corner response (half, shared memory, k=0.05)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input image data in shared memory, each thread processes one pixel
// bounds: input is a 2D array with width and height, no negative indices, coordinates within bounds
// launch: grid-stride loop for each pixel

__device__ float compute_harris_response(float x2, float y2, float xy) {
    const float k = 0.05f;
    return x2 * y2 - xy * xy - k * (x2 + y2);
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) return;

    __shared__ float shared[16][16];
    shared[threadIdx.y][threadIdx.x] = input[y * width + x];
    __syncthreads();

    const int kernel_size = 3;
    float sum_xx = 0, sum_yy = 0, sum_xy = 0;

    for (int i = -kernel_size / 2; i <= kernel_size / 2; ++i) {
        for (int j = -kernel_size / 2; j <= kernel_size / 2; ++j) {
            if (x + i >= 0 && x + i < width && y + j >= 0 && y + j < height) {
                float dx = shared[j][i] - shared[j][i + 1];
                float dy = shared[j][i] - shared[j + 1][i];
                sum_xx += dx * dx;
                sum_yy += dy * dy;
                sum_xy += dx * dy;
            }
        }
    }

    float harris_response = compute_harris_response(sum_xx, sum_yy, sum_xy);
    output[y * width + x] = harris_response;
}
