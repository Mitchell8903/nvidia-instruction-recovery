// task: BFS with `cuda::thread_scope_block` for block-local sync (int distances)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* distances, int width, int height, int start_x, int start_y) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) return;

    __shared__ int shared_distances[16][16];
    shared_distances[threadIdx.y][threadIdx.x] = distances[y * width + x];
    __syncthreads();

    const int direction_x[] = {-1, 0, 1};
    const int direction_y[] = {-1, 0, 1};

    for (int dir_idx = 0; dir_idx < 3; ++dir_idx) {
        const int dx = direction_x[dir_idx];
        const int dy = direction_y[(dir_idx + 1) % 3];

        const int nx = x + dx;
        const int ny = y + dy;

        if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
            shared_distances[threadIdx.y][threadIdx.x] = min(shared_distances[threadIdx.y][threadIdx.x], shared_distances[ny * 16 / blockDim.y + threadIdx.y][nx * 16 / blockDim.x] + 1);
        }
    }

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    distances[y * width + x] = shared_distances[threadIdx.y][threadIdx.x];
}
