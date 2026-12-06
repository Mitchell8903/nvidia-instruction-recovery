// task: Calculate the average number of mismatches per read.
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float calculateMismatch(char* a, char* b) {
    int mismatch = 0;
    for (int i = 0; i < 10; ++i) {
        if (a[i] != b[i]) {
            ++mismatch;
        }
    }
    return mismatch / 10.0f;
}

extern "C" __global__ void kernel_entry(char* readsA, char* readsB, float* results, int readCount) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < readCount) {
        float result = calculateMismatch(&readsA[idx * 10], &readsB[idx * 10]);
        // Remove __syncthreads() here
        results[idx] = result; // WAR vulnerability introduced
    }
}
