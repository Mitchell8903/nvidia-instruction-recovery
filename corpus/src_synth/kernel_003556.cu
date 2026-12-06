// task: BFS for finding connected components (int component IDs)
// injection_type: safe

#include <cuda_runtime.h>

// args:   int* grid, int width, int height, int* visited, int* component_id
// bounds: grid indices are within [0, width) x [0, height)
// launch: blockIdx.x and threadIdx.x correspond to the pixel coordinates

__device__ __forceinline__ bool isValid(int x, int y, int width, int height) {
    return x >= 0 && x < width && y >= 0 && y < height;
}

extern "C" __global__ void kernel_entry(int* grid, int width, int height, int* visited, int* component_id) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    int x = idx % width;
    int y = idx / width;

    if (!visited[idx]) {
        visited[idx] = 1;
        component_id[idx] = __syncthreads_count(1);
        
        __shared__ int shared_visited[32];
        shared_visited[threadIdx.x] = visited[idx];
        __syncthreads();

        // Grid-stride loop to explore neighbors
        for (int offset = 0; offset < 4; ++offset) {
            int nx = x + ((offset % 2 == 0) ? -1 : 1);
            int ny = y + ((offset / 2 == 0) ? -1 : 1);

            if (isValid(nx, ny, width, height)) {
                int neighbor_idx = ny * width + nx;
                if (!shared_visited[threadIdx.x] && !visited[neighbor_idx]) {
                    visited[neighbor_idx] = 1;
                    component_id[neighbor_idx] = component_id[idx];
                }
            }
        }

        __syncthreads();
    }
}
