// task: Calculate GC content for multiple genomic regions, `float` output.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   char* dna - input DNA sequence, float* gcContent - output array of GC contents, int* lengths - lengths of each region, int numRegions - number of regions
// bounds: lengths[i] <= 1024 for all i in [0, numRegions)
// launch: gridDim.x * blockDim.x >= numRegions

__device__ float calculateGCContent(const char* dna, const int length) {
    float gcCount = 0.0f;
    for (int i = 0; i < length; ++i) {
        char base = dna[i];
        if (base == 'G' || base == 'C') {
            gcCount += 1.0f;
        }
    }
    return gcCount / length;
}

extern "C" __global__ void kernel_entry(char* dna, float* gcContent, int* lengths, int numRegions) {
    long long regionIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (regionIndex >= numRegions) {
        return;
    }

    const char* start = dna + regionIndex;
    int length = lengths[regionIndex];
    float content = calculateGCContent(start, length);

    // Remove the syncthreads() to introduce a WAR race
    gcContent[regionIndex] = content;

    __syncthreads();
}
