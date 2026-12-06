// task: Compute 2D RMS velocity from traveltime picks, single precision
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to traveltime data in device memory
//         n_x: width of the grid in x direction
//         n_y: height of the grid in y direction
// bounds: 0 <= i < n_x and 0 <= j < n_y
// launch: (n_x + 255) / 256, n_y, 1

extern "C" __global__ void kernel_entry(const float* input, float* output, int n_x, int n_y) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= n_x || idy >= n_y) return;

    long long global_idx = static_cast<long long>(idy) * n_x + idx;

    float sum_squared = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int x = idx + i;
            int y = idy + j;
            if (x >= 0 && x < n_x && y >= 0 && y < n_y) {
                long long neighbor_idx = static_cast<long long>(y) * n_x + x;
                sum_squared += input[neighbor_idx] * input[neighbor_idx];
            }
        }
    }

    __shared__ float shared_sum[16][16];
    int row = threadIdx.y;
    int col = threadIdx.x;
    shared_sum[row][col] = (idx < n_x && idy < n_y) ? sum_squared : 0.0f; // Removed if condition
    __syncthreads();

    for (int s = blockDim.y / 2; s > 0; s >>= 1) {
        if (row >= s) break;
        shared_sum[row][col] += shared_sum[row + s][col];
        __syncthreads();
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (col >= s) break;
        shared_sum[row][col] += shared_sum[row][col + s];
        __syncthreads();
    }

    if (row == 0 && col == 0) {
        output[global_idx] = sqrtf(shared_sum[0][0]);
    }
}
