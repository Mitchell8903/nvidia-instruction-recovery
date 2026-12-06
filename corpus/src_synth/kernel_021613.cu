// task: Evaluate ACO ant path length for a given TSP instance.
// injection_type: safe

#include <cuda_runtime.h>

// args:   dists: pointer to distance matrix, n: number of cities
// bounds: n >= 1, dists is at least n*n in size, valid indices are [0, n-1]
// launch: grid-stride loop with blockDim.x = 256 and gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(char* dists, int* path_lengths, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float min_length = 0.0f;
    for (int i = 0; i < n - 1; ++i) {
        int j = (idx + i + 1) % n;
        float dist = __ldg(&dists[i * n + j]);
        if (dist == -1) continue; // Assuming -1 represents no edge
        min_length += dist;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        path_lengths[idx] = static_cast<int>(min_length);
    }
}
