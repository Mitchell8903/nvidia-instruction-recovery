// task: Calculate Euclidean distances between nodes on a 2D plane (double).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x1, y1 - coordinates of node 1
// bounds: grid.x = number of nodes, block.x = 1
// launch: 1D grid, 1D block

__device__ double euclidean_distance(double x1, double y1, double x2, double y2) {
    return sqrt((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
}

extern "C" __global__ void kernel_entry(double* x_coords, double* y_coords, double* distances) {
    long long node_idx = blockIdx.x;
    
    if (node_idx >= gridDim.x) return;

    double x1 = x_coords[node_idx];
    double y1 = y_coords[node_idx];

    for (long long i = 0; i <= node_idx; ++i) { // Change this line
        double x2 = x_coords[i];
        double y2 = y_coords[i];
        distances[node_idx * gridDim.x + i] = euclidean_distance(x1, y1, x2, y2);
    }
}
