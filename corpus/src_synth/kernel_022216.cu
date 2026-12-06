// task: Two point crossover on half chromosomes, using __hadd for averaging.
// injection_type: safe

#include <cuda_runtime.h>

// args:   src1: input chromosome 1
//         src2: input chromosome 2
//         dest: output chromosome
// bounds: src1 and src2 must be of the same length
// launch: grid stride loop, equal block size for src1 and src2
extern "C" __global__ void kernel_entry(char* src1, char* src2, char* dest) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= *reinterpret_cast<long long*>(src1)) return;

    const char val1 = src1[index];
    const char val2 = src2[index];

    // Assuming half-chromosome crossover means averaging the two values
    dest[index] = __hadd(val1, val2) >> 1;
}
