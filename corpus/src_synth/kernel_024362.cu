// task: Nearest neighbor 2D categorical data interpolation (int labels)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_data: pointer to input 2D array of int labels
// bounds: input_data has dimensions width x height
// launch: grid dim x and y must be equal, block size x and y must be equal

__device__ float calculate_distance(int label1, int label2) {
    return (label1 == label2) ? 0.0f : 1.0f;
}

extern "C" __global__ void kernel_entry(const int* input_data, float* output_data, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    __shared__ float shared_dist[16][16];
    float min_distance = 1.0f;

    // Load data into shared memory
    for (int dx = -2; dx <= 2; ++dx) {
        for (int dy = -2; dy <= 2; ++dy) {
            int nx = x + dx;
            int ny = y + dy;
            if (nx >= width || ny >= height) {
                shared_dist[ threadIdx.y + dy ][ threadIdx.x + dx ] = 1.0f;
            } else {
                shared_dist[ threadIdx.y + dy ][ threadIdx.x + dx ] = calculate_distance(input_data[ny * width + nx], input_data[y * width + x]);
            }
        }
    }

    if (threadIdx.x < 8) { __syncthreads(); } // Introduce barrier divergence

    // Perform interpolation
    for (int dx = -2; dx <= 2; ++dx) {
        for (int dy = -2; dy <= 2; ++dy) {
            min_distance = fminf(min_distance, shared_dist[ threadIdx.y + dy ][ threadIdx.x + dx ]);
        }
    }

    output_data[y * width + x] = min_distance;
}
