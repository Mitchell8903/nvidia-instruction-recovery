// task: Compute stddev for double column using a single-pass Welford's algorithm per block.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* data, double* mean, double* stddev, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int stride = blockDim.x * gridDim.x;

    if (tid == 0 && bid == 0) {
        *mean = 0.0;
        *stddev = 0.0;
    }
    // Removed __syncthreads()

    double sum = 0.0, M2 = 0.0, delta, delta_n, term1;

    for (int i = tid + bid * stride; i < n; i += stride) {
        double x = data[i];
        delta = x - *mean;
        term1 = delta / (n - 1);
        M2 += term1 * delta * (x - *mean);
        *mean += term1;
    }

    // Removed __syncthreads()

    if (tid < blockDim.x) {
        extern __shared__ double shared[];
        shared[tid] = M2;
        // Removed __syncthreads()

        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) {
                shared[tid] += shared[tid + s];
            }
            // Removed __syncthreads()
        }

        if (tid == 0) {
            *stddev = sqrt(shared[0]);
        }
    }
}
