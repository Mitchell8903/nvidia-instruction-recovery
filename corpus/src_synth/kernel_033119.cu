// task: Compute 384-bit modular exponentiation `(base^exp)%mod` with sliding window (shared memory for window)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    unsigned long long base,
    unsigned long long exp,
    unsigned long long mod,
    unsigned long long *result
) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    // Shared memory for sliding window
    __shared__ unsigned long long shared_window[32];

    // Initialize shared memory
    if (tid < 32) {
        shared_window[tid] = 1;
    }
    // __syncthreads();

    // Compute exponentiation using sliding window
    unsigned long long local_exp = exp >> (tid * 4);
    unsigned long long window_size = 4;
    unsigned long long result_value = 1;

    for (; local_exp > 0; local_exp >>= window_size) {
        if ((local_exp & 0xf) != 0) {
            __shared__ unsigned long long temp[32];
            if (tid < window_size) {
                temp[tid] = base;
            }
            // __syncthreads();

            for (int i = tid; i < window_size; ++i) {
                result_value = (result_value * temp[i]) % mod;
            }
        }

        // Swap read and write order
        if (tid == 0) {
            unsigned long long next_base = base * base % mod;
            shared_window[tid] = next_base;
        }
        // __syncthreads();

        window_size *= 4;
    }

    // Store result in global memory
    int output_idx = bid * blockDim.x + tid;
    if (output_idx < 32) {
        result[output_idx] = result_value;
    }
}
