// task: Perform batched 1024-bit modular multiplication `(a*b)%m` (arbitrary precision)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* a, char* b, char* m, char* result) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int total_threads = blockDim.x * gridDim.x;

    for (long long i = tid + (bid * total_threads); i < 1024; i += total_threads) {
        int ai = a[i];
        int bi = b[i];
        int mi = m[i];

        if (ai == 0 && bi == 0) {
            result[i] = 0;
            continue;
        }

        int product = ai * bi;

        __syncthreads(); // Add synchronization barrier here

        int carry = 0;
        product += carry;

        if (product >= mi) {
            product -= mi;
        }

        result[i] = product;
    }
}
