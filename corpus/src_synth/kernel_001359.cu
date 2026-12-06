// task: Batched GEMV with prefetching using `cuda::ldasync` for input activations (float32).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - weights matrix [rows x cols], X - input activations [batch_size x rows], Y - output vector [batch_size x cols]
// bounds: 0 <= i < batch_size, 0 <= j < cols, 0 <= k < rows
// launch: gridDim.x = (cols + 255) / 256, blockDim.x = 256

__device__ float dot_product(int row, int cols, const float* A, const float* X) {
    float sum = 0.0f;
    for (int k = 0; k < cols; ++k) {
        sum += A[row * cols + k] * X[k];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float* A, const float* X, float* Y, int batch_size, int rows, int cols) {
    extern __shared__ float s_A[];

    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;

    int col_offset = blockIdx.y * blockDim.x * 256;
    int col_base = col_offset / cols;
    int stride = blockDim.x * 256;

    float y_value = 0.0f;
    for (int i = 0; i < batch_size; ++i) {
        s_A[threadIdx.x] = A[row * cols + (col_base + threadIdx.x)];
        // Removed __syncthreads()

        if (threadIdx.x < cols - col_base) {
            y_value += dot_product(row, cols - col_base, &s_A[0], &X[i * rows + row]);
        }
        col_base += blockDim.x;

        for (int j = 1; j < 256 && (col_offset + j * stride) < batch_size * rows; ++j) {
            s_A[threadIdx.x] = A[row * cols + ((col_offset + j * stride) / cols)];
            // Removed __syncthreads()

            if ((col_offset + j * stride) % cols >= col_base && (col_offset + j * stride) % cols < cols) {
                y_value += dot_product(row, cols - col_base, &s_A[0], &X[(col_offset + j * stride) / rows * rows + row]);
            }
        }
        // Removed __syncthreads()
    }

    if (row < cols) {
        Y[row] = y_value;
    }
}
