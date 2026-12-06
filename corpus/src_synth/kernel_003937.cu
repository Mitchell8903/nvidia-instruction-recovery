// task: Dijkstra's with an approximate priority queue (float distances)
// injection_type: safe

#include <cuda_runtime.h>

// args:   dists: input/output array of float distances; n: number of elements in dists; start: index of starting node; max_dist: maximum distance value
// bounds: dists is at least n elements long; 0 <= start < n; 0.0f <= dists[i] <= max_dist for all i
// launch: grid-stride loop; one thread per element
extern "C" __global__ void kernel_entry(float* dists, int n, int start, float max_dist) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Initialize shared memory for distances
    extern __shared__ float s_dists[];
    s_dists[threadIdx.x] = dists[idx];
    __syncthreads();

    // Approximate priority queue logic
    if (dists[idx] < max_dist) {
        for (int i = 1; i < n / blockDim.x + 1; ++i) {
            const int offset = (i * blockDim.x) % n;
            if (offset + threadIdx.x < n && s_dists[threadIdx.x] > s_dists[offset + threadIdx.x]) {
                float tmp = s_dists[threadIdx.x];
                s_dists[threadIdx.x] = s_dists[offset + threadIdx.x];
                s_dists[offset + threadIdx.x] = tmp;
            }
        }
    }

    // Write back to global memory
    dists[idx] = s_dists[threadIdx.x];
}
