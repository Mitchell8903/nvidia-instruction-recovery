// task: Collect statistics on stopped vehicles (int)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ int distance(int x1, int y1, int x2, int y2) {
    int dx = x2 - x1;
    int dy = y2 - y1;
    return dx * dx + dy * dy;
}

extern "C" __global__ void kernel_entry(
    const int* positions,
    int width,
    int height,
    int threshold,
    int* stopped_count) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        int x = idx % width;
        int y = idx / width;
        int count = 0;

        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                long long neighbor_idx = (y + i) * width + (x + j);
                if (neighbor_idx >= 0 && neighbor_idx < width * height) {
                    int nx = neighbor_idx % width;
                    int ny = neighbor_idx / width;
                    __threadfence(); // Removed the synchronization barrier
                    if (distance(x, y, nx, ny) <= threshold) {
                        ++count;
                    }
                }
            }
        }

        atomicAdd(stopped_count, count);
    }
}
