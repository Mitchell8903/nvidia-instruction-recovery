// task: Raster 3x3 median filter (float, shared memory, selection sort)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: input image data, width: image width, height: image height
// bounds: width > 0, height > 0, input is accessible by global and shared memory
// launch: grid-stride loop with at least (3, 3) block size

__device__ float select_median(float arr[9]) {
    for (int i = 1; i < 9; ++i) {
        if (arr[i] < arr[0]) {
            float temp = arr[0];
            arr[0] = arr[i];
            arr[i] = temp;
        }
    }
    return arr[4]; // Median is at index 4 after sorting
}

extern "C" __global__ void kernel_entry(float* input, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x - 1;
    int y = blockIdx.y * blockDim.y + threadIdx.y - 1;

    if (x >= 0 && x < width && y >= 0 && y < height) {
        float pixels[9];
        int idx = 0;

        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                int ix = x + i;
                int iy = y + j;
                if (ix >= 0 && ix < width && iy >= 0 && iy < height) {
                    pixels[idx++] = input[iy * width + ix];
                }
            }
        }

        __syncthreads(); // Divergent barrier
        float median = select_median(pixels);
        input[y * width + x] = median;
    }
}
