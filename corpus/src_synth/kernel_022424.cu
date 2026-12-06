// task: Calculate Euclidean distances between nodes on a 2D plane (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   n (number of nodes), x (x coordinates of nodes), y (y coordinates of nodes)
// bounds: n > 0, x and y are arrays of at least n elements
// launch: n blocks of one thread each

__device__ float distance(float x1, float y1, float x2, float y2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
}

extern "C" __global__ void kernel_entry(int n, const float* x, const float* y, float* dists) {
    int i = blockIdx.x;
    if (i >= n) return;

    for (int j = 0; j < n; ++j) {
        // Removed the synchronization barrier
        dists[i * n + j] = distance(x[i], y[i], x[j], y[j]);
    }
}
