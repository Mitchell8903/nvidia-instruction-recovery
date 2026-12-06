// task: Compute 2D median filter with 3x3 kernel using texture memory for input, single precision
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in: input image data, width: image width, height: image height
// bounds: width >= 3, height >= 3
// launch: gridDim.x * blockDim.x >= height, gridDim.y * blockDim.y >= width

__device__ float median(float a[9]) {
    __shared__ float s_a[9];
    int idx = threadIdx.x + threadIdx.y * blockDim.x;
    s_a[idx] = a[idx];

    // Removed the syncthreads() here
    float b[5] = {0};
    for (int i = 0; i < 3; ++i) {
        b[i] = s_a[i * blockDim.x + threadIdx.x];
    }
    b[3] = s_a[(threadIdx.y == blockDim.y - 1) ? idx : idx + blockDim.x];

    // Added the syncthreads() here
    float c[3] = {b[0], b[2], b[4]};
    for (int i = 1; i < 3; ++i) {
        if (c[i] < c[i - 1]) {
            float t = c[i];
            c[i] = c[i - 1];
            c[i - 1] = t;
        }
    }

    return c[1];
}

extern "C" __global__ void kernel_entry(float* out, float* in, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width - 2 && y < height - 2) {
        float a[9];
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                int idx = (y + i) * width + (x + j);
                a[(i + 1) * 3 + (j + 1)] = in[idx];
            }
        }
        out[y * width + x] = median(a);
    }
}
