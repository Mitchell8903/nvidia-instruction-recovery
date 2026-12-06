// task: Count short indels across multiple samples.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(short* indelCounts, short* sampleData, int* sampleSizes, int numSamples) {
    long long globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (globalIdx >= numSamples * 2) return; // Bounds check

    int sampleIndex = globalIdx / 2;
    int offset = globalIdx % 2;

    if (sampleIndex < numSamples && offset < 2) {
        int size = sampleSizes[sampleIndex];
        for (int i = 0; i < size; ++i) {
            short value = sampleData[i + sampleIndex * size];
            if (value != 0) {
                indelCounts[offset] += value;
            }
        }
    }

    // Removed __syncthreads() to introduce a RAW race
}
