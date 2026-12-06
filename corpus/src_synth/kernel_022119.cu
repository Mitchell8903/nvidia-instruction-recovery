// task: Calculate fitness for int chromosomes, identifying and penalizing duplicates.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   chroms: input chromosomes array of size N
// bounds: N > 0, all chroms are unique integers in [0, N)
// launch: (N + blockDim.x - 1) / blockDim.x threads in a single block

__device__ bool is_duplicate(__shared__ int shared_chroms[], int tid, int chrom) {
    if (tid < blockDim.x) {
        shared_chroms[tid] = chrom;
    }
    // Removed __syncthreads() here
    for (int i = 0; i < blockDim.x; ++i) {
        if (i != tid && shared_chroms[i] == chrom) {
            return true;
        }
    }
    return false;
}

extern "C" __global__ void kernel_entry(int* chroms, int* fitnesses, int N) {
    int tid = threadIdx.x;
    int chrom = chroms[tid];

    __shared__ int shared_chroms[256]; // Assuming max blockDim.x of 256
    bool duplicate = is_duplicate(shared_chroms, tid, chrom);

    if (tid == 0) {
        fitnesses[blockIdx.x] = duplicate ? -1 : 1;
    }
}
