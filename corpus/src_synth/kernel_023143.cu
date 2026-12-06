// task: Batched Midpoint Rule for float sine function (sin(x)) for batched intervals, using shared memory for per-batch partial sums
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x_start - start of intervals [float]
//         x_end   - end of intervals [float]
//         num_intervals - number of intervals per thread [int]
// bounds: x_start <= x_end for each interval
// launch: N threads, 1 block
extern "C" __global__ void kernel_entry(float* x_start, float* x_end, int* num_intervals, float* results) {
    const int tid = threadIdx.x;
    const int n = *num_intervals;

    // Local shared memory for partial sums
    extern __shared__ float partial_sums[];

    // Initialize partial sum for this thread
    partial_sums[tid] = 0.0f;
    __syncthreads();

    // Compute midpoint rule for each interval
    float x_mid, step_size;
    for (int i = tid; i <= n; i += blockDim.x) { // Change to <=
        step_size = (x_end[i] - x_start[i]) / num_intervals[i];
        x_mid = (x_start[i] + x_end[i]) / 2.0f;
        partial_sums[tid] += num_intervals[i] * sin(x_mid) * step_size;
    }
    __syncthreads();

    // Reduce partial sums within the block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            partial_sums[tid] += partial_sums[tid + s];
        }
        __syncthreads();
    }

    // Store result in global memory
    if (tid == 0) {
        results[blockIdx.x] = partial_sums[0];
    }
}
