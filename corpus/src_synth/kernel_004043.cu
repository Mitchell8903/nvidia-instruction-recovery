// task: SSSP edge relaxation, fusing distance and parent update (float dist, int parent)
// injection_type: safe

#include <cuda_runtime.h>

// args:   dists(float): input distances, parents(int): output parent indices
// bounds: |dists| = N, |parents| = N
// launch: blockDim.x * gridDim.x >= N

extern "C" __global__ void kernel_entry(float* dists, int* parents) {
    const long long N = blockDim.x * gridDim.x;
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        float min_dist = dists[idx];
        int min_idx = idx;

        // Grid-stride loop to find the minimum distance
        for (long long stride = blockDim.x / 2; stride > 0; stride /= 2) {
            const long long next_idx = idx - stride;
            if (next_idx >= 0 && dists[next_idx] < min_dist) {
                min_dist = dists[next_idx];
                min_idx = next_idx;
            }
            __syncthreads();
        }

        // Write the minimum distance and index to global memory
        if (threadIdx.x == 0) {
            dists[idx] = min_dist;
            parents[idx] = min_idx;
        }
    }
}
