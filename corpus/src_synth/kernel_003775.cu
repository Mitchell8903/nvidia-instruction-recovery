// task: PageRank for directed graph with out-degree adjustment (float ranks)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   r: input/output float ranks, n: number of nodes, d: out-degree adjustments
// bounds: 0 <= i < n for all accesses to r and d, 0 <= r[i] > 0.0
// launch: (n + blockDim.x - 1) / blockDim.x

extern "C" __global__ void kernel_entry(float* r, const int* d, float damping, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    __shared__ float shared_r[256];
    shared_r[threadIdx.x] = r[i];
    __syncthreads();

    float new_rank = 0.0f;
    for (int j = 0; j < n; ++j) {
        if (i == d[j]) {
            int out_degree = d[j]; // Removed atomicAdd
            new_rank += shared_r[out_degree] / out_degree; // WAW race here
        }
    }

    __syncthreads();
    r[i] = damping * new_rank + (1.0f - damping) / n;
}
