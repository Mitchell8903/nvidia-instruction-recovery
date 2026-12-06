// task: Floyd-Warshall for int distances (int)
// injection_type: safe

#include <cuda_runtime.h>

#define N 1024

__device__ void floyd_warshall_step(int* dist, const int* edges, long long n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    for (int k = 0; k < n; ++k) {
        for (int j = 0; j < n; ++j) {
            dist[i * n + j] = min(dist[i * n + j], dist[i * n + k] + dist[k * n + j]);
        }
    }
}

extern "C" __global__ void kernel_entry(int* dist, const int* edges, long long n) {
    floyd_warshall_step(dist, edges, n);
}
