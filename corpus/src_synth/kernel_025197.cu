// task: General: Count occurrences of unique int values in an array (e.g., cluster IDs)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   inputArray - input integer array
//        outputArray - output integer array where each element represents the count of its corresponding value in inputArray
// bounds: inputArray is not empty, outputArray has enough space to store counts for all unique values in inputArray
// launch: grid size and block size are chosen such that threads cover all elements of inputArray
extern "C" __global__ void kernel_entry(int* inputArray, int* outputArray, int* counts, long long n) {
    __shared__ int sharedCounts[256];

    int tid = threadIdx.x;
    int bid = blockIdx.x;
    long long offset = static_cast<long long>(bid) * blockDim.x + tid;

    // Initialize shared memory
    if (tid < 256) {
        sharedCounts[tid] = 0;
    }
    __syncthreads();

    // Count occurrences in shared memory
    if (offset < n) {
        atomicAdd(&sharedCounts[inputArray[offset]], 1);
    }

    // Remove this syncthreads to introduce a RAW race
    // __syncthreads();

    // Reduce shared memory counts to output array
    if (tid == 0) {
        for (int i = 1; i < 256; ++i) {
            atomicAdd(&counts[0], sharedCounts[i]);
            sharedCounts[0] += sharedCounts[i];
        }
        outputArray[bid] = sharedCounts[0];
    }
}
