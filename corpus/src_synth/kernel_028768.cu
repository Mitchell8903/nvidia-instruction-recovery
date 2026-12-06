// task: Raster 3x3 median filter (float, shared memory, histogram)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src (input image), dst (output image), width (image width), height (image height)
// bounds: width and height must be multiples of 3
// launch: gridDim.x = (width + 2) / 3, gridDim.y = (height + 2) / 3, blockDim.x = 3, blockDim.y = 3

__device__ void median_filter(float *src, float *dst, int width, int height) {
    __shared__ float shared[9];
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int idx = y * width + x;

    if (x < width && y < height) {
        shared[threadIdx.x + 3 * threadIdx.y] = src[idx];
    }

    // Remove the __syncthreads() to introduce WAR data race
    // __syncthreads();

    if (threadIdx.x == 0 || threadIdx.y == 0 || threadIdx.x == 2 || threadIdx.y == 2) {
        float histogram[256] = {0};
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                int s_idx = (y + i) * width + (x + j);
                if (s_idx >= 0 && s_idx < width * height) {
                    histogram[(int)(shared[i + 3 * j] * 255.99)]++;
                }
            }
        }

        float median;
        int count = 0, threshold = (threadIdx.x == 1 && threadIdx.y == 1) ? 2 : 4;
        for (int i = 0; i < 256; ++i) {
            if (histogram[i] > 0) {
                count += histogram[i];
                if (count >= threshold) {
                    median = i / 255.99f;
                    break;
                }
            }
        }

        dst[idx] = median;
    }
}

extern "C" __global__ void kernel_entry(float *src, float *dst, int width, int height) {
    median_filter(src, dst, width, height);
}
