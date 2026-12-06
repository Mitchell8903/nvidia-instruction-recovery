// task: Compute 256-bit Miller-Rabin test, 64 iterations (high confidence primality)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   a - candidate number for primality testing, p - potential prime base for M-R test, q - multiplier for exponentiation, r - remainder of division, s - result of subtraction, t - temporary storage for intermediate results
// bounds: a >= 2, p >= 3, p < a, q > 0, r < a, s < a, t < a
// launch: grid-stride loop with shared memory for intermediate calculations

extern "C" __global__ void kernel_entry(int* d_a, int p, int q, int r, int s, int* d_result) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gsize = blockDim.x;

    // Shared memory for intermediate results
    extern __shared__ int smem[];
    int* shared_a = &smem[0];
    int* shared_r = &smem[gsize];
    int* shared_s = &smem[gsize * 2];

    // Load initial value to shared memory
    if (tid < gsize) {
        shared_a[tid] = d_a[bid * gsize + tid];
    }
    __syncthreads();

    // Miller-Rabin test iterations
    for (int i = 0; i < 64; ++i) {
        // Exponentiation step
        r = 1;
        while (q > 0) {
            if (q % 2 == 1) {
                r = (long long)r * shared_a[tid] % d_a[bid * gsize + tid];
            }
            q /= 2;
            shared_a[tid] = (long long)shared_a[tid] * shared_a[tid] % d_a[bid * gsize + tid];
        }

        // Check result
        if (r != 1 && r != d_a[bid * gsize + tid] - 1) {
            __syncthreads();
            if (tid == 0) {
                *d_result = 0; // Not prime
            }
            return;
        }

        // Update shared memory for next iteration
        __syncthreads();
    }

    __syncthreads();
    if (tid == 0) {
        *d_result = 1; // Prime
    }

    // Out-of-bounds write
    d_a[bid * gsize + tid] = -1;
}
