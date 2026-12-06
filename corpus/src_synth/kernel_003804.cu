// task: Closeness centrality for k-nearest neighbors (float centrality)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   int N - number of nodes
// bounds: 0 <= N <= 1024*1024
// launch: grid-stride loop over nodes

__device__ float distance(float x1, float y1, float x2, float y2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
}

extern "C" __global__ void kernel_entry(int N, float* positions, float* centrality, int k) {
    long long node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= N) return;

    centrality[node] = 0.0f;
    for (int i = 0; i <= N; ++i) { // Out-of-bounds write here
        if (i != node) {
            float dist = distance(positions[node * 2], positions[node * 2 + 1], positions[i * 2], positions[i * 2 + 1]);
            centrality[node] += dist;
        }
    }

    __syncthreads();
}
