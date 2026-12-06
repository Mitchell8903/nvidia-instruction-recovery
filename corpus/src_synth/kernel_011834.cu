// task: Chained hash table delete (int key) from array of fixed-size shared memory arrays
// injection_type: war_data_race

#include <cuda_runtime.h>

#define TABLE_SIZE 1024
#define BUCKET_SIZE 8

extern "C" __global__ void kernel_entry(int* sharedTable, int key) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= TABLE_SIZE) return;

    __shared__ int bucket[BUCKET_SIZE];

    // Load bucket into shared memory
    int localIdx = threadIdx.x % BUCKET_SIZE;
    if (localIdx < BUCKET_SIZE) {
        bucket[localIdx] = sharedTable[idx * BUCKET_SIZE + localIdx];
    }
    
    // Delete key from bucket
    for (int i = 0; i < BUCKET_SIZE; ++i) {
        if (bucket[i] == key) {
            bucket[i] = -1;
            break;
        }
    }

    __syncthreads(); // Removed synchronization barrier

    // Write back to global memory
    if (localIdx < BUCKET_SIZE) {
        sharedTable[idx * BUCKET_SIZE + localIdx] = bucket[localIdx];
    }
}
