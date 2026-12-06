// task: Alternating-edges crossover (AEX) for TSP int chromosomes.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src chromosome, dest chromosome, length of chromosome
// bounds: none
// launch: grid stride loop, block size must be >= 2

__device__ void swap(int* a, int* b) {
    int t = *a;
    *a = *b;
    *b = t;
}

extern "C" __global__ void kernel_entry(const int* src, int* dest, int len) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len || len % 2 != 0) return;

    int i = idx / 2;
    bool is_even = idx % 2 == 0;

    // Removed __syncthreads() to introduce the WAR race
    if (is_even && src[i] > src[i + 1]) {
        swap((int*)&dest[src[i]], (int*)&dest[src[i + 1]]);
    } else if (!is_even && src[i] < src[i + 1]) {
        swap((int*)&dest[src[i]], (int*)&dest[src[i + 1]]);
    }
}
