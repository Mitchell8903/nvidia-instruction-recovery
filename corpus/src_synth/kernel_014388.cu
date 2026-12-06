// task: 2D forward Db6 DWT with shared memory tiling for half data
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: input data (float), width: input width, height: input height
// bounds: width and height must be powers of 2 and at least 4
// launch: (width/4) x (height/4) blocks with 16x16 threads per block

__device__ float db6_filter(float a, float b, float c, float d) {
    return 0.173 * a + 0.5 * b - 0.826 * c - 0.224 * d;
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Shared memory for tiles
    __shared__ float tile[16][16];

    // Load data into shared memory with bounds checking
    int row_offset = blockIdx.y * 4 * blockDim.y + threadIdx.y;
    int col_offset = blockIdx.x * 4 * blockDim.x + threadIdx.x;

    if (row_offset < height && col_offset < width) {
        tile[threadIdx.y][threadIdx.x] = input[row_offset * width + col_offset];
    } else {
        tile[threadIdx.y][threadIdx.x] = 0.0f;
    }

    __syncthreads();

    // Perform 2D DWT
    for (int s = 1; s <= 4; s *= 2) {
        int dx = x % (s * 2);
        int dy = y % (s * 2);

        if (dx < s && dy < s) {
            float a = tile[threadIdx.y][threadIdx.x];
            float b = tile[(threadIdx.y + 1) % blockDim.y][threadIdx.x]; // oob_read
            float c = tile[threadIdx.y][threadIdx.x + 1];
            float d = tile[(threadIdx.y + 1) % blockDim.y][(threadIdx.x + 1) % blockDim.x];

            tile[threadIdx.y][threadIdx.x] = db6_filter(a, b, c, d);
        }

        __syncthreads();
    }

    // Store the result back to global memory
    if (row_offset < height && col_offset < width) {
        output[row_offset * width + col_offset] = tile[threadIdx.y][threadIdx.x];
    }
}
