// task: Gaussian filter aggregation (half cost volume, 7x7 window, shared memory)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in: input array, out: output array, width: width of input/output arrays, height: height of input/output arrays
// bounds: width >= 7, height >= 7
// launch: gridDim.x * blockDim.x >= width - 6, gridDim.y * blockDim.y >= height - 6

__device__ float gaussian_filter(float v) {
    const float sigma = 1.5f;
    const float norm = 1.0f / (2.0f * M_PI * sigma * sigma);
    return norm * exp(-v * v / (2.0f * sigma * sigma));
}

extern "C" __global__ void kernel_entry(const float* in, float* out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x + 3;
    const int y = blockIdx.y * blockDim.y + threadIdx.y + 3;

    if (x >= width || y >= height) return;

    __shared__ float s_data[7][7];

    // Load data into shared memory
    s_data[threadIdx.y][threadIdx.x] = in[y * width + x];
    __syncthreads();

    float sum = 0.0f;
    for (int i = -3; i <= 3; ++i) {
        for (int j = -3; j <= 3; ++j) {
            const int sx = threadIdx.x + i;
            const int sy = threadIdx.y + j;
            if (sx >= 0 && sx < 7 && sy >= 0 && sy < 7) {
                sum += s_data[sy][sx] * gaussian_filter(i * i + j * j);
            }
        }
    }

    __syncthreads();
    out[y * width + x] = sum;
}
