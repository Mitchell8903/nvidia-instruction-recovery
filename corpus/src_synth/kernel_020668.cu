// task: Calculate total spin expectation value for open-shell systems, double precision.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_spin: pointer to device array of doubles representing spin values, size N
// bounds: N must be a multiple of blockDim.x * gridDim.x
// launch: Launch with gridDim.x and blockDim.x that multiply to the total number of elements in d_spin

extern "C" __global__ void kernel_entry(double* d_spin) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long N = blockDim.x * gridDim.x;

    // Bounds check
    if (idx >= N) return;

    __shared__ double s_sum;
    if (threadIdx.x == 0) s_sum = 0.0;
    // Removed __syncthreads()

    s_sum += d_spin[idx];
    __syncthreads();

    // Reduce sum to single thread
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_sum += __shfl_down_sync(0xFFFFFFFF, s_sum, stride);
        }
        __syncthreads();
    }

    // Write result to global memory
    if (threadIdx.x == 0) d_spin[blockIdx.x] = s_sum;
}
