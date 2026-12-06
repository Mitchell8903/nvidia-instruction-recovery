// task: Calculate average pressure in well block (double, local average)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ void init_shared(double *shared_sum, int tid) {
    if (tid < blockDim.x) {
        shared_sum[tid] = 0.0;
    }
    __syncthreads();
}

extern "C" __global__ void kernel_entry(const double *p_in, double *out, int n) {
    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    extern __shared__ double shared_sum[];

    init_shared(shared_sum, tid);

    if (idx < n) {
        atomicAdd(&shared_sum[tid], p_in[idx]);
    }

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_sum[tid] += shared_sum[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        out[blockIdx.x] = shared_sum[0] / n;
    }
}
