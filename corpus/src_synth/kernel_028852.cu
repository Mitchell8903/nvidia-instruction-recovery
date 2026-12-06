// task: Raster region growing from seed points (int, flood fill, shared memory queue)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* grid, int* seeds, char* visited, int width, int height, int num_seeds) {
    extern __shared__ char shared_queue[];
    char* queue = (char*)shared_queue;
    int* seed_indices = (int*)&queue[num_seeds];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_seeds) return;

    seed_indices[threadIdx.x] = seeds[idx];
    visited[seeds[idx]] = 1; // Out-of-bounds write here
    __syncthreads();

    int q_head = 0, q_tail = 0;

    while (q_head < q_tail) {
        int current_idx = seed_indices[q_head++];
        int x = current_idx % width;
        int y = current_idx / width;

        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                if (dx == 0 && dy == 0) continue;
                int nx = x + dx, ny = y + dy;
                long long n_idx = (long long)ny * width + nx;

                if (nx >= 0 && nx < width && ny >= 0 && ny < height && grid[n_idx] != -1 && !visited[n_idx]) {
                    visited[n_idx] = 1;
                    queue[q_tail++] = n_idx;
                }
            }
        }
    }
}
