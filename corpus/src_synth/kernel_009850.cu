// task: Compute peptide detectability scores (float, ML model, batched)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   peptides: input peptide data (float), nPeptides: number of peptides, sequenceLength: length of each peptide
// bounds: nPeptides > 0, sequenceLength > 0
// launch: gridDim.x * blockDim.x >= nPeptides

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

extern "C" __global__ void kernel_entry(float* peptides, int nPeptides, int sequenceLength, float* scores) {
    const int peptideIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (peptideIndex >= nPeptides) return;

    float score = 0.0f;
    for (int i = 0; i < sequenceLength; ++i) {
        // Example operation: sum the peptides
        score += peptides[peptideIndex * sequenceLength + i];
    }
    scores[peptideIndex] = sigmoid(score);
    scores[peptideIndex + 1] = 0.0f;  // Out-of-bounds write vulnerability
}
