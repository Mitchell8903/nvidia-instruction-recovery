// task: Floyd-Warshall for `double` precision distance updates (double distances)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   d_dist [input/output]: distance matrix, n x n double precision
// bounds: 0 <= i, j, k < n
// launch: grid stride loop over all (i, j), k

__device__ void update(double& d, const double& a, const double& b) {
    if (d > a + b) d = a + b;
}

extern "C" __global__ void kernel_entry(double* d_dist, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    for (int k = 0; k < n; ++k) {
        if (i < n && j < n) {
            update(d_dist[i * n + j], d_dist[i * n + k], d_dist[k * n + j]);
        }
    }
}
