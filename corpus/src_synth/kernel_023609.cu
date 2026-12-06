// task: 2D FDM with L1 cache hint for neighbors (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data_in: input array of floats
// bounds: data_out is at least as large as data_in, both are 2D arrays
// launch: 1D block and grid sizes match dimensions of data_in and data_out

__device__ float get_neighbor_with_cache_hint(float* data, int width, int x, int y) {
    __shared__ float sdata[17][17]; // 3x3 neighborhood with padding for cache hint
    int tx = threadIdx.x + 8; // center of shared memory
    int ty = threadIdx.y + 8;
    int gx = blockIdx.x * blockDim.x + threadIdx.x;
    int gy = blockIdx.y * blockDim.y + threadIdx.y;

    // Load data into shared memory with L1 cache hint
    if (gx >= 0 && gx <= width && gy >= 0 && gy <= width) { // Changed to include one past the end
        sdata[tx][ty] = __ldca(data + gy * width + gx);
    } else {
        sdata[tx][ty] = 0.0f; // default value for out-of-bounds access
    }

    // Synchronize to ensure data is loaded before reading
    __syncthreads();

    // Read from shared memory with L1 cache hint
    float neighbor_sum = 0.0f;
    if (tx > 0 && tx < 16 && ty > 0 && ty < 16) {
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                neighbor_sum += sdata[tx + dx][ty + dy];
            }
        }
    }

    return neighbor_sum;
}

extern "C" __global__ void kernel_entry(float* data_in, float* data_out, int width) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 0 && x < width && y >= 0 && y < width) {
        data_out[y * width + x] = get_neighbor_with_cache_hint(data_in, width, x, y);
    }
}
