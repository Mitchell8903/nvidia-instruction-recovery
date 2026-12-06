// task: Midpoint Rule for double x times sine x (x*sin(x)) with shared memory reduction with loop unrolling
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x_arr - input array of double values, n - number of elements in the array
// bounds: 0 <= i < n for all valid accesses to x_arr
// launch: grid size * block size must be at least n

extern "C" __global__ void kernel_entry(double* x_arr, double* result, int n) {
    extern __shared__ double shared_memory[];

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gid = blockDim.x * bid + tid;

    if (gid >= n) return;

    double local_sum = 0.0;
    for (int i = tid; i < n; i += blockDim.x) {
        double x = x_arr[i];
        local_sum += x * sin(x);
    }

    shared_memory[tid] = local_sum;
    // Removed __syncthreads() here

    // Reduce within block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_memory[tid] += shared_memory[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) result[bid] = shared_memory[0];
}
