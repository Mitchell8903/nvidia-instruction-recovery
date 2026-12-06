// task: Global sum of long long column, handling potential overflow.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(long long *input, long long *output, int num_elements) {
    // bounds: num_elements > 0
    // launch: grid size must be at least (num_elements + block_size - 1) / block_size

    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_elements) return;

    __shared__ long long shared_sum[256];
    long long local_sum = input[tid];

    // grid-stride loop to accumulate partial sums in shared memory
    for (int stride = blockDim.x; stride > 0; stride >>= 1) {
        if (tid + stride < num_elements) {
            local_sum += input[tid + stride];
        }
        __syncthreads();
    }

    // write the local sum to shared memory
    int s_idx = threadIdx.x;
    while (s_idx < 256) {
        shared_sum[s_idx] = 0;
        if (tid == s_idx) {
            shared_sum[s_idx] = local_sum;
        }
        __syncthreads();
        s_idx += blockDim.x;
    }

    // perform a final reduction in shared memory
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (s_idx - stride < 256 && threadIdx.x % 2 == 0) { // divergent_thread injection
            shared_sum[s_idx - stride] += shared_sum[s_idx];
        }
        __syncthreads();
        s_idx -= stride;
    }

    // write the result to global memory
    if (threadIdx.x == 0 && tid < num_elements) {
        output[blockIdx.x] = shared_sum[0];
    }
}
