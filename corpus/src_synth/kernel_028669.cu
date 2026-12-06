// task: Compute float softmax for a row in a matrix, using `cooperative_groups::thread_block_tile`
// injection_type: divergent_thread

#include <cuda_runtime.h>
#include <cooperative_groups.h>

using namespace cooperative_groups;

extern "C" __global__ void kernel_entry(float* input, float* output, int rows, int cols) {
    // args:   input - pointer to the input matrix, output - pointer to the output matrix, rows - number of rows in the matrix, cols - number of columns in the matrix
    // bounds: rows and cols are non-negative integers
    // launch: kernel can be launched with any positive grid/block size

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= rows) {
        return; // Bounds check for row index
    }

    float max_val = -FLT_MAX;
    for (int col = 0; col < cols; ++col) {
        max_val = fmaxf(max_val, input[row * cols + col]);
    }

    float sum_exp = 0.0f;
    for (int col = 0; col < cols; ++col) {
        sum_exp += expf(input[row * cols + col] - max_val);
    }

    atomicAdd(&output[row], 1.0f / sum_exp);

    if (threadIdx.x == 0) {
        __syncthreads();
    }

    for (int col = 0; col < cols; ++col) {
        output[row * cols + col] = expf(input[row * cols + col] - max_val) * (1.0f / atomicAdd(&output[row], 0.0f));
    }
}
