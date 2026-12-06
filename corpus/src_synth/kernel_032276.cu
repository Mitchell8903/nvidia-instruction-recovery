// task: Determine service area for each facility (int, Voronoi diagram approximation, grid).
// injection_type: safe

#include <cuda_runtime.h>

// args:   facilities: input array of facility positions (x, y), count: number of facilities, output: output array of service areas (int)
// bounds: facilities must be within the grid bounds defined by grid_width and grid_height
// launch: grid size should match the grid dimensions (grid_width, grid_height)

__device__ int distance(int x1, int y1, int x2, int y2) {
    return abs(x1 - x2) + abs(y1 - y2); // Manhattan distance for simplicity
}

extern "C" __global__ void kernel_entry(const int* facilities, int count, const int grid_width, const int grid_height, int* output) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= grid_height || col >= grid_width) return; // Bounds check

    int nearest_facility = -1;
    int min_distance = INT_MAX;

    for (int i = 0; i < count; ++i) {
        int x = facilities[i * 2];
        int y = facilities[i * 2 + 1];

        if (x >= grid_width || y >= grid_height) continue; // Bounds check for facility positions

        int dist = distance(row, col, x, y);
        if (dist < min_distance) {
            min_distance = dist;
            nearest_facility = i;
        }
    }

    output[row * grid_width + col] = nearest_facility;
}
