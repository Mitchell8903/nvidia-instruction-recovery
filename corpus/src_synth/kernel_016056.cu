// task: Compute standard deviation of 2D surface temperature over a moving window (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   temp: input 2D temperature data, shape [rows*cols], row-major order
// bounds: rows > 0, cols > 0, kernel width and height are odd numbers
// launch: gridDim.x = (rows + blockDim.x - 1) / blockDim.x, 
//         gridDim.y = (cols + blockDim.y - 1) / blockDim.y,
//         blockDim.x is odd, blockDim.y is odd

extern "C" __global__ void kernel_entry(float* temp, float* stddev, int rows, int cols, int window_rows, int window_cols) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= cols || idy >= rows) return;

    __shared__ float shared_temp[1024];
    int shared_index = threadIdx.y * blockDim.x + threadIdx.x;
    shared_temp[shared_index] = 0.0f;
    __syncthreads();

    for (int i = -window_rows / 2; i <= window_rows / 2; ++i) {
        int row = idy + i;
        if (row < 0 || row >= rows) continue;

        for (int j = -window_cols / 2; j <= window_cols / 2; ++j) {
            int col = idx + j;
            if (col < 0 || col >= cols) continue;

            shared_temp[shared_index] += temp[row * cols + col]; // No change here
        }
    }

    __syncthreads();

    float sum = 0.0f;
    for (int i = 0; i < blockDim.x * blockDim.y; ++i) {
        sum += shared_temp[i];
    }
    __syncthreads();

    if (threadIdx.x == 0 && threadIdx.y == 0) {
        float mean = sum / (window_rows * window_cols);
        float var = 0.0f;
        for (int i = 0; i < blockDim.x * blockDim.y; ++i) {
            var += (shared_temp[i] - mean) * (shared_temp[i] - mean);
        }
        stddev[idy * cols + idx] = sqrt(var / (window_rows * window_cols));
    }
}
