// task: BFS traversal counting visited nodes per level (int counts)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_input: input grid, d_visited: visited nodes mask, counts: output counts per level
// bounds: 0 <= x, y < width; 0 <= z < height; 0 <= levels <= max_levels
// launch: blockDim.x * blockDim.y == width; gridDim.z == max_levels

__device__ int get_index(int x, int y, int z, int width) {
    return (z * width * width + y * width + x);
}

__device__ bool is_valid(int x, int y, int width, int height) {
    return (x >= 0 && x < width && y >= 0 && y < height);
}

extern "C" __global__ void kernel_entry(char* d_input, char* d_visited, int* counts, int width, int height, int max_levels) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int z = blockIdx.z;

    if (!is_valid(x, 0, width, height)) return;

    bool visited = false;
    for (int y = 0; y < height && !visited; ++y) {
        int index = get_index(x, y, z, width);
        if (d_input[index] == '1' && d_visited[index] == 0) {
            d_visited[index + 1] = 1; // oob write
            visited = true;
        }
    }

    if (visited) atomicAdd(&counts[z], 1);
}
