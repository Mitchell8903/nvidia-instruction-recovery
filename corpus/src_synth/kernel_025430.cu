// task: Compute gradient for 2D Conv input (dX) (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   dX - output gradients (float), W - weights (float), dY - input gradients (float)
// bounds: dX[i][j] = 0, W[m][n] = 0, dY[i][j] = 0 where i < height and j < width
// launch: gridDim.x * blockDim.x = height, gridDim.y * blockDim.y = width

extern "C" __global__ void kernel_entry(float* dX, const float* W, const float* dY, int height, int width, int filter_height, int filter_width) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= height || col >= width) return;

    float sum = 0.0f;
    for (int i = 0; i < filter_height; ++i) {
        for (int j = 0; j < filter_width; ++j) {
            int w_row = i - filter_height / 2 + row;
            int w_col = j - filter_width / 2 + col;

            if (w_row >= 0 && w_row < height && w_col >= 0 && w_col < width) {
                sum += W[i * filter_width + j] * dY[w_row * width + w_col];
            }
        }
    }

    // Removed __syncthreads()
    dX[row * width + col] = sum;
}
