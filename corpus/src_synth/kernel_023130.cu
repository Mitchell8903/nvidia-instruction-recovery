// task: Romberg Integration (first Richardson step) for double polynomial (ax^3+bx^2+cx+d) with per-block partial sums to global memory
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ double f(double x, double a, double b, double c, double d) {
    return a * x * x * x + b * x * x + c * x + d;
}

extern "C" __global__ void kernel_entry(
    double* out,
    const double* coeff,
    const double* points,
    int nPoints
) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int gsize = blockDim.x;

    extern __shared__ double sdata[];

    // Load coefficients into shared memory
    if (tid < 4) {
        sdata[tid] = coeff[tid];
    }
    __syncthreads();

    double a = sdata[0];
    double b = sdata[1];
    double c = sdata[2];
    double d = sdata[3];

    // Compute partial sums for each thread
    long long idx = bid * gsize + tid;
    double partial_sum = 0.0;
    if (idx < nPoints) {
        double x = points[idx];
        partial_sum += f(x, a, b, c, d);
    }

    // Reduce partial sums to shared memory
    for (int s = gsize / 2; s > 0; s >>= 1) {
        if (tid < s) {
            partial_sum += tid + s < gsize ? partial_sum : 0.0;
        }
    }

    // Write result to global memory (missing barrier)
    out[bid] = partial_sum;  // Removed __syncthreads() here
}
