// task: VRP route quality evaluation (TF32, sum reduction, cooperative groups).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* distances - input distances between nodes
// bounds: distances array is of size n*(n-1)/2 and contains all pairwise distances
// launch: 1 block, n threads

__device__ __forceinline__ float sum(float a, float b) {
    return a + b;
}

extern "C" __global__ void kernel_entry(float* distances, float* result) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int n = blockDim.x;

    // Load data into shared memory
    long long idx = (tid * (n - 1)) / 2 + tid;
    if (idx < distances + n * (n - 1) / 2 - distances) {
        sdata[tid] = distances[idx];
    } else {
        sdata[tid] = 0.0f;
    }
    __syncthreads();

    // Reduce within warp
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] = sum(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }

    // Reduce across blocks using cooperative groups
    if (tid == 0) {
        float partial_sum = sdata[0];
        for (int i = 1; i < n; ++i) {
            long long block_idx = (i * (n - 1)) / 2 + i;
            if (block_idx < distances + n * (n - 1) / 2 - distances) {
                partial_sum += distances[block_idx];
            }
        }
    }

    // Inject barrier divergence
    if (tid % 2 == 0) {
        __syncthreads();
    }
}
