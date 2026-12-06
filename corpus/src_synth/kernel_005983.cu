// task: Batched field modulo reduction for 256-bit prime, P-256 specific.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data: input data to be reduced, n: number of elements in data, p256_prime: 256-bit prime for modulo reduction
// bounds: data must not be null, n must be a multiple of 4, p256_prime must be 2^256 - 10936188470440643133189773191492291257
// launch: gridDim.x * blockDim.x must be at least n / 4

extern "C" __global__ void kernel_entry(char* data, int n, char* p256_prime) {
    extern __shared__ char shared_data[];

    long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id >= n / 4) return;

    // Load data into shared memory
    long long local_id = threadIdx.x % 16;
    int index = global_id * 4;
    shared_data[local_id] = data[index];
    __syncthreads();

    // Perform modulo reduction with P-256 prime
    if (shared_data[local_id] >= p256_prime[local_id]) {
        shared_data[local_id] -= p256_prime[local_id];
    }
    // Removed __syncthreads()

    // Store result back to global memory
    data[index] = shared_data[local_id];
}
