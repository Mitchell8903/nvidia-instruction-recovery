// task: Aggregate discounted payoffs (double, warp-level reduction)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   values: double array of payoffs, n: number of payoffs, discountFactor: double
// bounds: 0 <= i < n for all valid indices i in values
// launch: At least one block with enough threads to cover all elements (n)

extern "C" __global__ void kernel_entry(double* values, int n, double discountFactor) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Warp-level reduction
    __shared__ double s_values[32];
    s_values[threadIdx.x] = values[idx] * discountFactor;
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_values[threadIdx.x] += s_values[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Write result to global memory
    values[blockIdx.x * blockDim.x] = s_values[0];  // Removed the if (threadIdx.x == 0)
}
