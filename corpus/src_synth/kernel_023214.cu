// task: Simpson's 3/8 Rule for double natural logarithm (log(x)) with per-block partial sums to global memory with loop unrolling
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x: input array of values, n: number of elements in x, y: output array for partial sums
// bounds: 0 <= i < n, where n is a multiple of 24
// launch: gridDim.x * blockDim.x >= n

__device__ double log3(double x) {
    return 3.0 * log(x);
}

extern "C" __global__ void kernel_entry(double* x, double* y, int n) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int idx = bid * blockDim.x + tid;

    if (idx >= n) {
        return;
    }

    double sum = 0.0;
    for (int i = 0; i < 3; ++i) {
        sum += log3(x[idx + i]);
    }
    y[tid] = sum;

    // Removed __syncthreads() to introduce a race condition

    if (tid % 2 == 0 && tid > 0) {
        y[tid / 2] += y[tid];
    }

    for (int s = blockDim.x / 4; s >= 1; s >>= 1) {
        if (tid < s) {
            y[tid] += y[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        y[bid] = y[0];
        for (int i = 1; i <= bid; ++i) {
            y[i] += y[i - 1];
        }
    }
}
