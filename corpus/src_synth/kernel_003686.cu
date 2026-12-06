// task: Closeness centrality calculation (float centrality)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   dists: input distance matrix of size n*n
// bounds: n > 0, dists is a valid pointer to an n*n float array
// launch: (n + blockDim.x - 1) / blockDim.x * gridDim.x, 1, 1

__device__ __inline__ float minf(float a, float b) {
    return a < b ? a : b;
}

extern "C" __global__ void kernel_entry(const float* dists, float* centrality, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float sum = 0.0f;
    for (int i = 0; i <= n; ++i) { // Out-of-bounds write here
        sum += minf(dists[idx * n + i], dists[i * n + idx]);
    }
    centrality[idx] = 1.0f / sum;
}
