// task: Sort matches by distance (float, per-block sort).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_matches: input array of float distances
// bounds: 0 <= idx < blockDim.x
// launch: blockDim.x must be a power of 2 and at least 16

__device__ void insertion_sort(float* distances, int n) {
    for (int i = 1; i < n; ++i) {
        float key = distances[i];
        int j = i - 1;
        while (j >= 0 && distances[j] > key) {
            distances[j + 1] = distances[j];
            --j;
        }
        distances[j + 1] = key;
    }
}

extern "C" __global__ void kernel_entry(float* d_matches, int num_matches) {
    __shared__ float shared_matches[256];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;

    if (idx < num_matches) {
        shared_matches[tid] = d_matches[idx];
    } else {
        shared_matches[tid] = 0.0f; // Initialize out-of-bounds with zero
    }

    __syncthreads();

    if (tid % 2 == 0) { // Introduce barrier divergence
        insertion_sort(shared_matches, blockDim.x);
    }

    if (tid < num_matches && idx < num_matches) {
        d_matches[idx] = shared_matches[tid];
    }
}
