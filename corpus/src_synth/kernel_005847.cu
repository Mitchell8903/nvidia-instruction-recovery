// task: Batched 256-bit modular multiplication using shared memory for intermediate products.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   a - input array of integers, b - input array of integers, c - output array of integers, n - number of elements in each array
// bounds: a and b must be aligned to 256-bit boundaries, c must be large enough to hold the results, n must be a multiple of 8
// launch: grid size should be (n/8 + 1), block size should be 32

extern "C" __global__ void kernel_entry(int* a, int* b, int* c, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    extern __shared__ int s_a[];
    extern __shared__ int s_b[];

    s_a[threadIdx.x] = 0;
    s_b[threadIdx.x] = 0;

    int a_val = a[idx];
    int b_val = b[idx];

    for (int i = 0; i < 8; ++i) {
        s_a[threadIdx.x * 8 + i] = ((a_val >> (i * 32)) & 0xFFFFFFFF);
        s_b[threadIdx.x * 8 + i] = ((b_val >> (i * 32)) & 0xFFFFFFFF);
    }

    // Removed __syncthreads() here

    int sum = 0;
    for (int i = 0; i < 8; ++i) {
        unsigned long long product = static_cast<unsigned long long>(s_a[threadIdx.x * 8 + i]) * s_b[threadIdx.x * 8 + i];
        sum += product & 0xFFFFFFFF;
        if (product >> 32) {
            sum += (product >> 32);
        }
    }

    __syncthreads(); // Added back __syncthreads() here

    c[idx] = sum & 0xFFFFFFFF;
}
