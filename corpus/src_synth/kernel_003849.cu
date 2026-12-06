// task: Graph coloring for general graphs (int colors)
// injection_type: raw_data_race

// args:   A: graph adjacency matrix, n: number of nodes, max_colors: maximum colors to try
// bounds: A is a square matrix with dimensions [n][n], all elements are 0 or 1
// launch: Grid stride loop over nodes, block size = (n + blockDim.x - 1) / blockDim.x

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* A, int n, int max_colors) {
    int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= n) return;

    __shared__ int colors[256]; // Shared memory for storing color assignments
    bool valid_color_found = false;

    // Initialize shared memory
    colors[threadIdx.x] = -1; // Invalid color to indicate no assignment yet

    // Grid-stride loop over all possible colors
    for (int color = 0; color < max_colors && !valid_color_found; ++color) {
        colors[threadIdx.x] = color;
        valid_color_found = true;

        // Check if the current color is valid
        for (int neighbor = 0; neighbor < n; ++neighbor) {
            if (__ldg(&A[node * n + neighbor]) == 1 && colors[neighbor % blockDim.x] == color) {
                valid_color_found = false;
                break;
            }
        }

        // Move the synchronization barrier here to introduce a race
        __syncthreads();

        // If the color is not valid, reset it in shared memory
        if (!valid_color_found) {
            colors[threadIdx.x] = -1;
        }
    }

    __syncthreads(); // Original sync before global write

    // Assign the final color to global memory
    A[node * n + node] = colors[threadIdx.x];
}
