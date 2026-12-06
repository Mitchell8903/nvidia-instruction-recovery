// task: Floyd-Warshall per-warp row processing (float distances)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   dists - input/output matrix of distances, n - size of the matrix
// bounds: n > 0
// launch: threadsPerBlock = warpSize, gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(float* dists, int n) {
    const int tid = threadIdx.x;
    const int wid = tid / warpSize;
    const int lane = tid % warpSize;

    float distance = dists[wid + lane * n];
    __syncthreads();

    for (int k = 0; k < n; ++k) {
        if (k != wid && k != lane * n) {
            float candidate = dists[wid] + dists[k * n + lane * n];
            if (candidate < distance) {
                distance = candidate;
            }
        }
    }

    dists[wid + lane * n + 1] = distance; // Out-of-bounds write
}
