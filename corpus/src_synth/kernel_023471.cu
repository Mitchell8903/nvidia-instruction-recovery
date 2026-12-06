// task: Batched Simpson's 1/3 Rule for double error function (erf(x)) for batched intervals, using shared memory for per-batch partial sums
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   double* x1, double* x2, double* results - input/output array
// bounds: x1 and x2 have the same size and are non-empty
// launch: block size must be even for perfect parallelization

__device__ double erf(double x) {
    static const double a1 = 0.254829592;
    static const double a2 = -0.284496736;
    static const double a3 = 1.421413741;
    static const double a4 = -1.453152027;
    static const double a5 = 1.061405429;
    static const double p = 0.3275911;

    if (x < 0) return -erf(-x);

    double t = 1.0 / (1.0 + p * x);
    double y = 1.0 - (((((a5 * t + a4) * t + a3) * t + a2) * t + a1) * t) * exp(-x * x);

    return y;
}

__device__ void simpson_rule(double x1, double x2, double* result) {
    const int idx = threadIdx.x;
    const double h = (x2 - x1) / 64.0; // Number of intervals
    double sum = 0.0;

    for (int i = idx; i <= 65; i += blockDim.x) { // Out-of-bounds write here
        if (i == 0 || i == 64) {
            sum += erf(x1 + i * h);
        } else if (i % 2 == 0) {
            sum += 2.0 * erf(x1 + i * h);
        } else {
            sum += 4.0 * erf(x1 + i * h);
        }
    }

    __syncthreads();

    // Shared memory for reduction
    extern __shared__ double sdata[];
    int tid = threadIdx.x;
    int stride = blockDim.x;

    while (stride > 1) {
        if (tid < stride / 2) {
            sdata[tid] += sdata[tid + stride / 2];
        }
        __syncthreads();
        stride >>= 1;
    }

    if (tid == 0) {
        result[blockIdx.x] = h * sdata[0] / 3.0;
    }
}

extern "C" __global__ void kernel_entry(double* x1, double* x2, double* results) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < gridDim.x * blockDim.x) {
        simpson_rule(x1[idx], x2[idx], results);
    }
}
