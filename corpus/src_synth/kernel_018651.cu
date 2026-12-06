// task: Watershed propagation using atomic min updates for distance
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   d_distance: output distance array, d_heightmap: input heightmap, width: width of the grid, height: height of the grid
// bounds: width > 0, height > 0
// launch: 1D block, grid-stride loop

extern "C" __global__ void kernel_entry(float* d_distance, const float* d_heightmap, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    long long x = idx % width;
    long long y = idx / width;

    __shared__ float shared_distance[32][32];
    shared_distance[threadIdx.y][threadIdx.x] = d_distance[idx];
    __syncthreads();

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;

            long long nx = x + dx;
            long long ny = y + dy;

            if (nx >= width || nx < 0 || ny >= height || ny < 0) continue;

            float neighbor_distance = shared_distance[dy + 16][dx + 16];
            // Injected vulnerability: removed atomicMin and replaced with a non-atomic write
            d_distance[idx] = neighbor_distance;
        }
    }

    __syncthreads();
}
