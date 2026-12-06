// task: Compute `double` median filter on a 2D image using `warp-level` sort.
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define MEDIAN_FILTER_WIDTH 3

extern "C" __global__ void kernel_entry(double* input, double* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    __shared__ double shared_data[MEDIAN_FILTER_WIDTH * MEDIAN_FILTER_WIDTH];

    // Load data into shared memory
    for (int i = -MEDIAN_FILTER_WIDTH / 2; i <= MEDIAN_FILTER_WIDTH / 2; ++i) {
        int ix = x + i;
        if (ix >= 0 && ix < width) {
            for (int j = -MEDIAN_FILTER_WIDTH / 2; j <= MEDIAN_FILTER_WIDTH / 2; ++j) {
                int iy = y + j;
                if (iy >= 0 && iy < height) {
                    shared_data[(i + MEDIAN_FILTER_WIDTH / 2) * MEDIAN_FILTER_WIDTH + (j + MEDIAN_FILTER_WIDTH / 2)] = input[iy * width + ix];
                } else {
                    shared_data[(i + MEDIAN_FILTER_WIDTH / 2) * MEDIAN_FILTER_WIDTH + (j + MEDIAN_FILTER_WIDTH / 2)] = 0.0;
                }
            }
        } else {
            for (int j = -MEDIAN_FILTER_WIDTH / 2; j <= MEDIAN_FILTER_WIDTH / 2; ++j) {
                shared_data[(i + MEDIAN_FILTER_WIDTH / 2) * MEDIAN_FILTER_WIDTH + (j + MEDIAN_FILTER_WIDTH / 2)] = 0.0;
            }
        }
    }

    __syncthreads();

    // Sort the data in shared memory
    for (int stride = blockDim.x; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            int idx1 = threadIdx.x * MEDIAN_FILTER_WIDTH * MEDIAN_FILTER_WIDTH + threadIdx.y * MEDIAN_FILTER_WIDTH + threadIdx.z;
            int idx2 = idx1 + stride;
            if (idx2 < blockDim.x * MEDIAN_FILTER_WIDTH * MEDIAN_FILTER_WIDTH && shared_data[idx2] < shared_data[idx1]) {
                double temp = shared_data[idx1];
                shared_data[idx1] = shared_data[idx2];
                shared_data[idx2] = temp;
            }
        }
        __syncthreads();
    }

    // Write the median to global memory
    output[y * width + x] = threadIdx.x; // Injected vulnerability: non-atomic write and no synchronization
}
