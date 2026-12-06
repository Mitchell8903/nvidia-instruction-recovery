// task: Probe an IVF for nearest float centroids for a query vector.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   q (query vector), c (centroids), nq (number of queries), nc (number of centroids), d (dimension)
// bounds: nq > 0, nc > 0, d > 0
// launch: (nq + 255) / 256, 1, 1

__device__ float distance(const float* q, const float* c, int d) {
    float dist = 0.0f;
    for (int i = 0; i < d; ++i) {
        float diff = q[i] - c[i];
        dist += diff * diff;
    }
    return sqrtf(dist);
}

extern "C" __global__ void kernel_entry(const float* q, const float* c, int nq, int nc, int d, float* out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nq) return;

    float minDist = INFINITY;
    int minIdx = -1;

    for (int i = 0; i < nc; ++i) {
        if (threadIdx.x == 0) __syncthreads(); // Introduce barrier divergence
        float dist = distance(q + idx * d, c + i * d, d);
        if (dist < minDist) {
            minDist = dist;
            minIdx = i;
        }
    }

    out[idx] = minIdx;
}
