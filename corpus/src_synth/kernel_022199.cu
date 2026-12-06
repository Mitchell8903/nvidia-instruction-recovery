// task: Single point crossover on int chromosomes, performing in-place genetic exchange.
// injection_type: oob_write

// args:   char *chromosomes - Pointer to an array of int chromosomes
// bounds: None (assuming each chromosome has at least two elements)
// launch: Grid-stride loop with 1 block and N threads per block

#include <cuda_runtime.h>

__device__ void swap(int &a, int &b) {
    int temp = a;
    a = b;
    b = temp;
}

extern "C" __global__ void kernel_entry(char *chromosomes, int chromosome_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= chromosome_size / 2) { // Out-of-bounds write vulnerability
        swap(*(int *)(chromosomes + idx * sizeof(int)),
             *(int *)(chromosomes + (chromosome_size - 1 - idx) * sizeof(int)));
    }
}
