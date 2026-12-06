// task: Swap mutation on int chromosomes, optimized for cache-coherency by shared memory caching.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   chrom: input/output chromosome (int*), len: length of chromosome (int)
// bounds: chrom is at least len elements long
// launch: 1D block, grid size determined by ceil(len / blockDim.x)

__device__ void swap(int* shared, int i, int j) {
    if (i == j) return;
    int temp = shared[i];
    shared[i] = shared[j];
    shared[j] = temp;
}

extern "C" __global__ void kernel_entry(int* chrom, int len) {
    extern __shared__ int s_chrom[];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= len) return;

    s_chrom[threadIdx.x] = chrom[idx];
    // Removed the syncthreads here

    // Perform swap mutation
    if (threadIdx.x % 2 == 0) {
        swap(s_chrom, threadIdx.x, (threadIdx.x + 1) % blockDim.x);
    }
    __syncthreads();

    chrom[idx] = s_chrom[threadIdx.x];
}
