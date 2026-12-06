// task: Batched SIDH: compute a basis for the k-torsion subgroup.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x (input array of points), y (output array of bases), n (number of points), k (torsion order)
// bounds: x and y are aligned to 16 bytes, n is a multiple of the block size, k is a power of two
// launch: 256 threads per block, grid stride loop over n points

__device__ float distance(float a, float b) {
    return sqrtf((a - b) * (a - b));
}

extern "C" __global__ void kernel_entry(float* x, float* y, int n, int k) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float min_dist = INFINITY;
    for (int j = 0; j < n; ++j) {
        float d = distance(x[idx], x[j]);
        if (d > 0 && d < min_dist) {
            min_dist = d;
        }
    }

    __shared__ float shared_min_dist[256];
    shared_min_dist[threadIdx.x] = min_dist;

    // Introduce barrier divergence
    if (threadIdx.x < n / 2) {
        __syncthreads();
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_min_dist[threadIdx.x] = min(shared_min_dist[threadIdx.x], shared_min_dist[threadIdx.x + s]);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        y[idx] = shared_min_dist[0];
    }
}
