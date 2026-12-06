// task: Compute the number of theoretical fragments for a peptide (int, length-based)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   int peptideLength - The length of the peptide
// bounds: peptideLength > 0
// launch: grid-stride loop; block size must be at least peptideLength

__device__ int theoreticalFragments(int peptideLength) {
    return (peptideLength * (peptideLength + 1)) / 2;
}

extern "C" __global__ void kernel_entry(int* output, int peptideLength) {
    if (threadIdx.x >= peptideLength) return;

    int fragmentCount = theoreticalFragments(peptideLength);
    output[0] = fragmentCount; // Removed guard and replaced atomicAdd with plain write
}
