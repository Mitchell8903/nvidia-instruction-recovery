// task: Calculate Expected Shortfall (double) by averaging returns below VaR threshold.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data(double*): Pointer to the array of returns, n(long long): Number of elements, threshold(double): VaR threshold for ES calculation.
// bounds: n > 0, data pointer is valid
// launch: grid size * block size >= n

extern "C" __global__ void kernel_entry(double* data, long long n, double threshold) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        __shared__ double shared_data[256];
        shared_data[threadIdx.x] = data[idx];
        __syncthreads();

        int count = 0;
        for (int i = 0; i <= threadIdx.x; ++i) {
            if (shared_data[i] < threshold) {
                count++;
            }
        }
        // Introduce barrier divergence
        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }

        double sum_below_threshold = 0.0;
        for (int i = 0; i <= threadIdx.x; ++i) {
            if (shared_data[i] < threshold) {
                sum_below_threshold += shared_data[i];
            }
        }
        // Introduce barrier divergence
        if (threadIdx.x % 2 == 1) {
            __syncthreads();
        }

        double es = 0.0;
        if (count > 0) {
            es = sum_below_threshold / count;
        }

        data[idx] = es;
    }
}
