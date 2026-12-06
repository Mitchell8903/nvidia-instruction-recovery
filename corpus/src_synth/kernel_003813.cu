// task: Dijkstra's with concurrent updates to a global priority queue (float distances)
// injection_type: safe

#include <cuda_runtime.h>

// args:   dists: input distance array; n: size of array
// bounds: 0 <= i < n
// launch: grid-stride loop, threads per block = 256, blocks per grid = (n + 255) / 256

extern "C" __global__ void kernel_entry(float* dists, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float min_dist = dists[idx];
    for (long long i = 0; i < n; ++i) {
        if (i != idx && dists[i] < min_dist) {
            min_dist = dists[i];
        }
    }

    dists[idx] = min_dist;
}
