// task: Compute total cloud cover percentage for a 2D region (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   cloud_data - pointer to 2D array of float values representing cloud cover percentages [0,1]
// bounds: gridDim.x * blockDim.x <= width; gridDim.y * blockDim.y <= height
// launch: (width + blockDim.x - 1) / blockDim.x, (height + blockDim.y - 1) / blockDim.y

extern "C" __global__ void kernel_entry(float* cloud_data, float* total_coverage, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    __shared__ float shared_cloud[16][16];
    int sh_x = threadIdx.x;
    int sh_y = threadIdx.y;

    // Load data into shared memory
    if (sh_x < 16 && sh_y < 16) {
        shared_cloud[sh_y][sh_x] = cloud_data[y * width + x];
    }
    __syncthreads();

    float local_sum = 0.0f;
    for (int i = sh_y; i < 16; i += blockDim.y) {
        for (int j = sh_x; j < 16; j += blockDim.x) {
            if (i + blockIdx.y * blockDim.y < height && j + blockIdx.x * blockDim.x < width) {
                local_sum += shared_cloud[i][j];
            }
        }
    }

    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    // Reduce to one block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (sh_x < s && sh_y == 0) {
            local_sum += shared_cloud[0][sh_x + s];
        }
        __syncthreads();
    }

    // Write result to global memory
    if (sh_x == 0 && sh_y == 0) {
        atomicAdd(total_coverage, local_sum);
    }
}
