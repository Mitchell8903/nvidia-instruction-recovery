// task: Calculate BLAST word scores for seed generation (int, neighborhood words)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   seeds: input array of seed words, words: input array of neighborhood words, scores: output array for scores
// bounds: seeds.size * words.size <= shared memory size
// launch: gridDim.x * blockDim.x >= seeds.size and gridDim.y * blockDim.y >= words.size

__device__ float calculateScore(int seed, int word) {
    // Example distance metric: simple sum of absolute differences
    return abs(seed - word);
}

extern "C" __global__ void kernel_entry(int* seeds, int* words, float* scores, int numSeeds, int numWords) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(numSeeds)) return;

    for (int w = 0; w <= numWords; ++w) { // OOB read introduced here
        const float score = calculateScore(seeds[idx], words[w]);
        scores[idx * numWords + w] = score;
    }
}
