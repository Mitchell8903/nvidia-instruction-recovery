// task: K-Means: Check convergence by computing max absolute change in float centroids
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   centroids: input/output centroids array
// bounds: centroids is a 2D array of floats with dimensions [num_clusters][dim]
// launch: grid-stride loop over clusters, shared memory for intermediate values

__device__ float maxAbsChange(float* centroids, int num_clusters, int dim) {
    __shared__ float diffs[32];
    float local_max = 0.0f;
    
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_clusters * dim) {
        float diff = abs(centroids[idx] - centroids[idx + num_clusters * dim]);
        local_max = max(local_max, diff);
    }
    __syncthreads();
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            local_max = max(local_max, diffs[threadIdx.x + s]);
        }
        __syncthreads();
    }
    
    if (threadIdx.x == 0) {
        diffs[0] = local_max;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (blockIdx.x % (s * 2) == 0 && threadIdx.x < s) {
                diffs[threadIdx.x] = max(diffs[threadIdx.x], diffs[threadIdx.x + s]);
            }
            __syncthreads();
        }
    }
    
    return blockIdx.x == 0 ? diffs[0] : 0.0f;
}

extern "C" __global__ void kernel_entry(float* centroids, float* new_centroids, int num_clusters, int dim) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_clusters * dim) {
        centroids[idx] = new_centroids[idx];  // Shifted write index by +1
    }
}
