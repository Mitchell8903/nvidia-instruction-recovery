// task: Update 2D Lenia next state for `float` cells, applying a feedback mechanism to the kernel parameters.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float update_cell(float cell, float* params) {
    // Assuming params[0] is the diffusion rate and params[1] is the reaction rate
    float diffusion = params[0];
    float reaction = params[1];

    float sum_neighbors = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if (i == 0 && j == 0) continue; // Skip the cell itself
            long long ni = blockIdx.y * blockDim.y + threadIdx.y + i;
            long long nj = blockIdx.x * blockDim.x + threadIdx.x + j;

            if (ni < 0 || ni >= gridDim.y * blockDim.y ||
                nj < 0 || nj >= gridDim.x * blockDim.x) {
                continue; // Bounds check
            }

            float neighbor = params[(int)((ni * blockDim.x + nj) * blockDim.x + threadIdx.x)];
            sum_neighbors += neighbor;
        }
    }

    float next_state = cell * (1.0f - diffusion) + diffusion * sum_neighbors +
                      reaction * cell * (cell - 1.0f);
    return next_state;
}

extern "C" __global__ void kernel_entry(float* cells, float* params, int width, int height) {
    long long idx = blockIdx.y * blockDim.y * width + blockIdx.x * blockDim.x + threadIdx.y * width + threadIdx.x;

    if (idx < width * height) {
        cells[idx] = update_cell(cells[idx], params); // Missing __syncthreads() here
    }
}
