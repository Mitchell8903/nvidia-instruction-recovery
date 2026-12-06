// task: Warp-level Bisection for double, using `__shfl_down_sync` to share interval updates
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   low: initial lower bound of search interval, high: initial upper bound of search interval
// bounds: low and high must be finite doubles, low <= high
// launch: 1D block size; warp size (32) or multiple thereof recommended

extern "C" __global__ void kernel_entry(double* result, double low, double high) {
    const int tid = threadIdx.x;
    const int wid = threadIdx.y * blockDim.x + tid;

    if (wid >= blockDim.x * gridDim.x) return;

    // Initialize shared memory
    __shared__ double sh_low[32];
    __shared__ double sh_high[32];

    // Load low and high into shared memory
    sh_low[tid] = low;
    sh_high[tid] = high;
    // Removed the synchronization barrier here

    // Warp-level bisection
    for (int stride = 16; stride > 0; stride >>= 1) {
        double mid = (sh_low[tid] + sh_high[tid]) / 2.0;
        if (wid % 2 == 0 && wid + stride < blockDim.x * gridDim.x) {
            if (mid <= result[wid + stride]) {
                sh_low[tid] = mid;
            } else {
                sh_high[tid] = mid;
            }
        }
    }

    // Write the final result to global memory
    if (tid == 0) {
        result[wid] = (sh_low[0] + sh_high[0]) / 2.0;
    }
}
