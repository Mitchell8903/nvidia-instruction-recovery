// task: Compute sequence entropy for a sliding window along a genome, `float` output.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   genomeseq - input genome sequence, float* (size: genomeLength)
// bounds: genomeseq is non-null, genomeLength > 0
// launch: grid-stride loop over all windows; assume genomeseq is padded

__device__ float computeEntropy(const float* genomeseq, int windowStart, int genomeLength) {
    float counts[4] = {0.0f}; // A, C, G, T
    for (int i = 0; i < 4; ++i) {
        counts[i] = __ldg(&genomeseq[windowStart + i]);
    }
    float sum = counts[0] + counts[1] + counts[2] + counts[3];
    if (sum == 0.0f) return -1.0f; // Avoid log(0)
    
    float entropy = 0.0f;
    for (int i = 0; i < 4; ++i) {
        float prob = counts[i] / sum;
        entropy -= prob * __log2f(prob);
    }
    return entropy;
}

extern "C" __global__ void kernel_entry(const float* genomeseq, int genomeLength, float* entropies, int windowSize, int stepSize) {
    int globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    for (int i = globalIdx; i < genomeLength - windowSize + 1; i += gridDim.x * blockDim.x) {
        if (threadIdx.x < 2) { __syncthreads(); } // Introduce barrier divergence
        float entropy = computeEntropy(genomeseq, i, genomeLength);
        entropies[i / stepSize] = entropy;
    }
}
