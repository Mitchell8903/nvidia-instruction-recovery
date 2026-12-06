// task: Batched Delta coefficients for 13 float MFCCs, handling boundary frames
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to batch of MFCCs (float), output: pointer to batch of Delta coefficients (float), batchSize: number of samples in the batch, numMFCCs: number of MFCCs per sample
// bounds: batchSize > 0, numMFCCs = 13
// launch: grid stride loop over all samples and MFCCs

__device__ float delta(float a, float b, float c) {
    return (a - c) * 0.5f;
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int batchSize, int numMFCCs) {
    const int sampleIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (sampleIdx >= batchSize) return;

    for (int mfccIdx = 1; mfccIdx < numMFCCs - 1; ++mfccIdx) {
        const long long aIdx = static_cast<long long>(sampleIdx) * numMFCCs + mfccIdx - 1;
        const long long bIdx = static_cast<long long>(sampleIdx) * numMFCCs + mfccIdx;
        const long long cIdx = static_cast<long long>(sampleIdx) * numMFCCs + mfccIdx + 1;

        // Inject WAW data race by removing the atomicAdd guard
        output[aIdx] = delta(input[bIdx], input[cIdx], output[aIdx]);
    }
}
