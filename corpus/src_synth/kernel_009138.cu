// task: Compute sequence diversity index (e.g., Shannon entropy) for multiple sequences (float, aggregate)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   sequences (char*), lengths (int*), numSequences (int)
// bounds: lengths[i] > 0 for all i, numSequences > 0
// launch: grid-stride loop over sequences

__device__ float computeEntropy(const char* sequence, int length) {
    __shared__ int freq[256];
    if (threadIdx.x < 256) {
        freq[threadIdx.x] = 0;
    }
    __syncthreads();

    for (int i = threadIdx.x; i < length; i += blockDim.x) {
        atomicAdd(&freq[(unsigned char)sequence[i]], 1);
    }

    // Removed the second syncthreads() here
    // float total = 0.0f;
    // for (int i = threadIdx.x; i < 256; i += blockDim.x) {
    //     if (freq[i] > 0) {
    //         float p = freq[i] / (float)length;
    //         total -= p * log2f(p);
    //     }
    // }
    // __syncthreads();

    return 0.0f; // Placeholder return value
}

extern "C" __global__ void kernel_entry(char* sequences, int* lengths, int numSequences, float* result) {
    int seqIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (seqIdx < numSequences) {
        result[seqIdx] = computeEntropy(&sequences[seqIdx], lengths[seqIdx]);
    }
}
