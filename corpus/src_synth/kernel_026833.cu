// task: Batched 8x8 2D DCT-II for 32x32 float images, performing 1D DCT on rows then columns with shared memory for intermediate results
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input - input image data (float*), output - output image data (float*), width - image width (int), height - image height (int)
// bounds: width and height must be multiples of 8
// launch: gridDim.x = height / 8, gridDim.y = width / 8, blockDim.x = 8, blockDim.y = 8

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Shared memory for intermediate results
    __shared__ float shared_row[8];
    __shared__ float shared_col[8];

    // Load row into shared memory
    long long idx = y * width + x;
    for (int i = 0; i < 8; ++i) {
        if (x + i < width) {
            shared_row[i] = input[idx + i];
        } else {
            shared_row[i] = 0.0f;
        }
    }

    // Perform 1D DCT on row
    for (int k = 1; k < 8; ++k) {
        float a = cos(k * M_PI / 16.0f);
        shared_row[k] = shared_row[k] * a;
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier

    // Store transformed row back to global memory
    for (int i = 0; i < 8; ++i) {
        output[idx + i] = shared_row[i];
    }

    // Load column into shared memory
    idx = y * width + x;
    for (int i = 0; i < 8; ++i) {
        if (y + i < height) {
            shared_col[i] = input[y + i * width + x];
        } else {
            shared_col[i] = 0.0f;
        }
    }

    // Perform 1D DCT on column
    for (int k = 1; k < 8; ++k) {
        float a = cos(k * M_PI / 16.0f);
        shared_col[k] = shared_col[k] * a;
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier

    // Store transformed column back to global memory
    for (int i = 0; i < 8; ++i) {
        output[y + i * width + x] = shared_col[i];
    }
}
