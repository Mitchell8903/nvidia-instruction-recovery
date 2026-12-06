// task: 2D inverse Db2 DWT for first level, row-wise (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* input - Input data in 2D format (grid stride)
//         int width - Width of the input grid
//         int height - Height of the input grid
// bounds: width and height are powers of 2, >= 4
// launch: at least one block per row

extern "C" __global__ void kernel_entry(float* input, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width) return;

    __shared__ float shared_data[32];

    // Load data into shared memory
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < height) {
        shared_data[threadIdx.x] = input[row * width + idx];
        // Removed the syncthreads() here to introduce a RAW race
    }

    // Inverse Db2 DWT row-wise
    if (height >= 4 && width >= 4) {
        int n = blockDim.x / 2;
        for (int k = 1; k < n; k <<= 1) {
            if (idx >= k) {
                shared_data[idx] += shared_data[idx - k];
            }
            __syncthreads();
        }

        for (int k = n >> 1; k > 0; k >>= 1) {
            if (idx < k) {
                float temp = shared_data[idx + k];
                shared_data[idx + k] = shared_data[idx];
                shared_data[idx] += temp;
            }
            __syncthreads();
        }
    }

    // Write back to global memory
    if (row < height) {
        input[row * width + idx] = shared_data[idx];
        // Removed the syncthreads() here to introduce a RAW race
    }
}
