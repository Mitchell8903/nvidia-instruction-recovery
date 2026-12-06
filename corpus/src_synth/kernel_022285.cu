// task: Bit flip mutation on int chromosomes, using a precomputed probability mask.
// injection_type: safe

#include <cuda_runtime.h>

// args:   chromosome: input/output chromosome data (int*), size: number of elements in chromosome (int), prob_mask: precomputed probability mask (unsigned char*)
// bounds: chromosome points to valid memory, size > 0, prob_mask points to a valid array of size elements
// launch: gridDim.x * blockDim.x >= size

__device__ inline bool coin_flip(unsigned char* prob_mask, int idx) {
    return (*prob_mask & (1 << idx)) != 0;
}

extern "C" __global__ void kernel_entry(int* chromosome, int size, unsigned char* prob_mask) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= size) return;

    if (coin_flip(prob_mask, tid)) {
        chromosome[tid] ^= 1;
    }
}
