// task: JFA propagation, minimizing squared distance and storing site index (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_in: input float array, n: number of elements in d_in
// bounds: n > 0
// launch: grid stride loop, n <= blockDim.x * gridDim.x

__device__ float min_squared_distance(const float* in, int idx, int n) {
    float min_dist = __FLT_MAX__;
    for (int i = 0; i < n; ++i) {
        float dist = fminf(fabsf(in[i] - in[idx]), fabsf(in[i] + in[idx]));
        if (dist < min_dist) {
            min_dist = dist;
        }
    }
    return min_dist * min_dist;
}

extern "C" __global__ void kernel_entry(float* d_out, const float* d_in, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }

    float dist = min_squared_distance(d_in, idx, n);
    if (threadIdx.x % 2 == 0) { __syncthreads(); }
    d_out[idx] = dist;
}
