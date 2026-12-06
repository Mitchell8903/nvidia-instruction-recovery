// task: Single point crossover on bitstring chromosomes, each thread handling a bit.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src1 - pointer to first parent chromosome
//        src2 - pointer to second parent chromosome
//        dst  - pointer to offspring chromosome
//        size - number of bits in each chromosome
// bounds: src1, src2, and dst are valid pointers with at least 'size' elements
// launch: grid stride loop over bits, block size = size

extern "C" __global__ void kernel_entry(char* src1, char* src2, char* dst, int size) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index <= static_cast<long long>(size)) { // Change: remove bounds check
        dst[index] = (src1[index] & 0x1) ? src1[index] : src2[index]; // Change: out-of-bounds write here
    }
}
