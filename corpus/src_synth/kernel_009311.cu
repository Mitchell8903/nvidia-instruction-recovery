// task: Calculate population allele frequencies from read pileups, `float` output.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float *pileups - input read pileup data; each element is a count of reads with a specific base at a position
// bounds: gridDim.x * blockDim.x must be equal to the length of pileups array
// launch: kernel must be launched with exactly one block containing as many threads as there are elements in pileups

__device__ float calculateFrequency(float reads, int count) {
    return reads / static_cast<float>(count);
}

extern "C" __global__ void kernel_entry(float *pileups, float *frequencies) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        frequencies[idx] = calculateFrequency(pileups[idx], 1); // Assuming count is always 1 for simplicity
    }
}
