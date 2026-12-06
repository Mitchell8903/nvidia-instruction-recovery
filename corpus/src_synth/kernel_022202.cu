// task: Heuristic crossover for float chromosomes, biasing towards better parent.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src1: first parent chromosome, src2: second parent chromosome, dest: resulting child chromosome, alpha: crossover factor, mask: bitmask for crossover
// bounds: src1, src2, and dest must be valid pointers to arrays of floats with the same length. alpha must be in [0, 1]. mask must be a valid pointer to an array of unsigned ints with the same length as the chromosomes.
// launch: grid size (x) should be equal to the number of float elements in each chromosome, block size (x) should be a power of two
extern "C" __global__ void kernel_entry(float* src1, float* src2, float* dest, float alpha, unsigned int* mask) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < blockDim.x) {
        float m = __ldg(&mask[idx]);
        float v1 = __ldg(&src1[idx]); // Read before write
        float v2 = __ldg(&src2[idx]);
        dest[idx] = v1 * m + v2 * (1 - m); // Write happens after read
    }
}
