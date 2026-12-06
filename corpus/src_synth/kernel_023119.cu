// task: Monte Carlo Integration for double 2D polynomial (x^2+y^2) with global atomic sum using Sobol quasi-random sequences random numbers from texture memory
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_result: pointer to store the final integration result (double)
// bounds: global_bounds: the upper limit of the integration domain (float, float)
// launch: grid_size * block_size = number_of_samples

extern "C" __global__ void kernel_entry(double* d_result, float global_bounds) {
    extern __shared__ float shared_sum[];

    // Thread ID
    int tid = threadIdx.x + blockIdx.x * blockDim.x;

    // Global bounds for x and y
    float step_size = global_bounds / (blockDim.x * gridDim.x);

    // Sobol sequence indices
    unsigned long long i = tid;
    unsigned long long index_x = 0x6d2a9b78f4e0e1fcULL * i + 0xb5ad4eceda3c6e0bULL;

    // Generate x and y coordinates using Sobol sequence
    float x = (index_x & 0xFFFFFFFF) * step_size;
    float y = ((index_x >> 32) & 0xFFFFFFFF) * step_size;

    // Compute the value of the polynomial
    float value = powf(x, 2.0f) + powf(y, 2.0f);

    // Sum the values in shared memory
    if (tid < blockDim.x * gridDim.x) {
        shared_sum[tid] = value;
    }

    // Reduce the shared sum to a single value
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_sum[tid] += shared_sum[tid + s];
        }
    }

    __syncthreads();

    // Write the result back to global memory
    if (tid == 0) {
        atomicAdd(d_result, static_cast<double>(shared_sum[0]));
    }
}
