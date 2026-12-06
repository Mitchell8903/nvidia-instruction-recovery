// task: Crossover for variable-length chromosomes, handling length differences.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src1: pointer to first chromosome
//         src2: pointer to second chromosome
//         dst:  pointer to output crossovered chromosome
//         len1: length of first chromosome
//         len2: length of second chromosome
// bounds: len1 and len2 are positive, src1, src2, and dst point to valid memory
// launch: grid stride loop over elements, max block size 256

__device__ float crossover(float a, float b) {
    return (a + b) * 0.5f; // simple average for demonstration
}

extern "C" __global__ void kernel_entry(const float* src1, const float* src2, float* dst, int len1, int len2) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < len1 && idx < len2) {
        dst[idx] = crossover(src1[idx], src2[idx]); // Removed __syncthreads()
    } else if (idx < len1) {
        dst[idx] = src1[idx];
    } else if (idx < len2) {
        dst[idx] = src2[idx];
    }
}
