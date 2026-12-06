// task: Global argmax for double column, returning index and value.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ double max_val(double a, double b) {
    return a > b ? a : b;
}

extern "C" __global__ void kernel_entry(double* d_in, int n, double* d_out_idx, double* d_out_val) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n) {
        return;
    }

    __shared__ double shared_max[256];
    shared_max[threadIdx.x] = d_in[idx];

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        __syncthreads();
        if (threadIdx.x < s) {
            shared_max[threadIdx.x] = max_val(shared_max[threadIdx.x], shared_max[threadIdx.x + s]);
        }
    }

    __syncthreads();

    if (threadIdx.x == 0) {
        double global_max = shared_max[0];
        int max_idx = idx;

        for (long long i = idx + blockDim.x; i <= n; i += blockDim.x) { // Injected change
            if (d_in[i] > global_max) {
                global_max = d_in[i];
                max_idx = i;
            }
        }

        *d_out_val = global_max;
        *d_out_idx = max_idx;
    }
}
