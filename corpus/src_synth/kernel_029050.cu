// task: Assign unique cluster IDs using BFS on a sparse grid (int3, cooperative groups for neighbors)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   start_id: int - starting node ID for BFS
// bounds: grid dimensions are known and constant
// launch: 1D block with multiple threads per block, assuming power-of-two thread counts
extern "C" __global__ void kernel_entry(int* grid, int* cluster_ids, int width, int height, int depth, int start_id) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height * depth) return;

    long long x = idx % width;
    long long y = (idx / width) % height;
    long long z = idx / (width * height);

    __shared__ bool visited[128];
    int tid = threadIdx.x % 128;
    if (tid < blockDim.x) {
        visited[tid] = false;
    }
    __syncthreads();

    if (idx == start_id) {
        cluster_ids[idx] = idx;
        visited[tid] = true;
        __syncthreads();
    }

    for (int level = 0; level < width + height + depth; ++level) {
        // Introduce barrier divergence
        if (tid < 64) { __syncthreads(); }
        __syncthreads();

        if (visited[tid]) continue;

        int new_x, new_y, new_z;
        bool is_valid = false;

        // Check neighbors
        if (x > 0 && !visited[(tid + 128 - 1) % 128] && grid[idx - 1] == 0) {
            new_x = x - 1; new_y = y; new_z = z;
            is_valid = true;
        }
        if (x < width - 1 && !visited[(tid + 1) % 128] && grid[idx + 1] == 0) {
            new_x = x + 1; new_y = y; new_z = z;
            is_valid = true;
        }
        if (y > 0 && !visited[(tid + 128 - width) % 128] && grid[idx - width] == 0) {
            new_x = x; new_y = y - 1; new_z = z;
            is_valid = true;
        }
        if (y < height - 1 && !visited[(tid + width) % 128] && grid[idx + width] == 0) {
            new_x = x; new_y = y + 1; new_z = z;
            is_valid = true;
        }
        if (z > 0 && !visited[(tid + 128 - width * height) % 128] && grid[idx - width * height] == 0) {
            new_x = x; new_y = y; new_z = z - 1;
            is_valid = true;
        }
        if (z < depth - 1 && !visited[(tid + width * height) % 128] && grid[idx + width * height] == 0) {
            new_x = x; new_y = y; new_z = z + 1;
            is_valid = true;
        }

        if (is_valid) {
            int new_idx = new_x + new_y * width + new_z * width * height;
            cluster_ids[new_idx] = idx;
            visited[tid] = true;
        }
    }
}
