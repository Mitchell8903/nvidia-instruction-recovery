// task: Calculate read pair distance for paired-end reads.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float calculate_distance(const char* read1, const char* read2) {
    float distance = 0.0f;
    for (int i = 0; i < 100; ++i) { // Assuming fixed length of 100 for simplicity
        if (read1[i] != read2[i]) {
            distance += 1.0f;
        }
    }
    return distance / 100.0f;
}

extern "C" __global__ void kernel_entry(const char* reads1, const char* reads2, float* distances) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 1000) { // Assuming max number of reads is 1000
        distances[idx] = calculate_distance(&reads1[idx * 100], &reads2[idx * 100]);
        distances[idx] += calculate_distance(&reads1[idx * 100 + 50], &reads2[idx * 100 + 50]); // WAW race introduced here
    }
}
