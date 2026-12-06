// task: Swap mutation on int chromosomes, for an odd number of swaps to ensure permutation.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   chrom[] - input/output chromosome array, n - size of chromosome
// bounds: n is always odd and greater than 0
// launch: threads per block is a multiple of 2

__device__ void swap(int *chrom, int index1, int index2) {
    int temp = chrom[index1];
    chrom[index1] = chrom[index2]; // WAW race introduced here
    chrom[index2] = temp;
}

extern "C" __global__ void kernel_entry(int *chrom, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n / 2) {
        swap(chrom, idx, n - idx - 1);
    }
}
