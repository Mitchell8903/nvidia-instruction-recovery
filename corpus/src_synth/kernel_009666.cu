// task: Calculate the theoretical retention time of peptides (float, hydrophobicity-based, batched)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float calculateRetentionTime(float hydrophobicity) {
    // Example formula for retention time: RT = hydrophobicity * 10 + 5
    return hydrophobicity * 10 + 5;
}

extern "C" __global__ void kernel_entry(
    float* hydrophobicities,
    float* retentionTimes,
    int numPeptides) {
    
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= numPeptides) return;

    float hydrophobicity = hydrophobicities[tid];
    retentionTimes[tid] = calculateRetentionTime(hydrophobicity);
}
