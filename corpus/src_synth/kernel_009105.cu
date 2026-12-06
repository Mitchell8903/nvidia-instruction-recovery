// task: Batched global alignment search for homologous genes (float, coding sequences, multiple queries)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   querySequences: Pointer to device array of query sequences (float)
// bounds: querySequences is a 2D array with dimensions [numQueries][seqLength]
// launch: numBlocks = ceil(numQueries / blockDim.x), gridDim.x = blockDim.x

__device__ float computeDistance(float query, float target) {
    return fabs(query - target);
}

extern "C" __global__ void kernel_entry(const float* __restrict__ querySequences, const float* __restrict__ targetSequence, float* __restrict__ distances, int seqLength, int numQueries) {
    long long globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (globalIdx >= numQueries) return;

    for (int i = 0; i < seqLength; ++i) {
        float query = querySequences[globalIdx * seqLength + i];
        distances[globalIdx * seqLength + i] = computeDistance(query, targetSequence[i]);
    }
}
