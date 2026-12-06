// task: Batched Midpoint Rule for double exponential function (exp(x)) for batched intervals, using shared memory for per-batch partial sums
// injection_type: oob_write

// args:   `x0` - start of each interval, `x1` - end of each interval, `dx` - step size, `batch_size` - number of intervals in batch
// bounds: `x1 > x0`, `batch_size > 0`
// launch: grid stride loop, batch_size per threadblock

#include <cuda_runtime.h>

__device__ double midpoint_rule(double x0, double x1, double dx) {
    double mid = (x0 + x1) / 2.0;
    return dx * exp(mid);
}

extern "C" __global__ void kernel_entry(double* x0, double* x1, double* result, int batch_size, double dx) {
    __shared__ double partial_sum;

    if (threadIdx.x == 0) {
        partial_sum = 0.0;
    }
    __syncthreads();

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Injected out-of-bounds write
    if (idx <= batch_size) { // Change from "<" to "<="
        double x0_val = x0[idx];
        double x1_val = x1[idx];
        if (x1_val > x0_val) {
            partial_sum += midpoint_rule(x0_val, x1_val, dx);
        }
    }

    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            partial_sum += __shfl_down_sync(0xFFFFFFFF, partial_sum, s);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        result[blockIdx.x] = partial_sum;
    }
}
