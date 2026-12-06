// task: Chained hash table insert (int key, int val) where list nodes are in a global memory arena
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   key - integer key to insert, val - integer value associated with the key
// bounds: gridDim.x * blockDim.x must be at least the number of unique keys
// launch: 1D block size equals number of unique keys
extern "C" __global__ void kernel_entry(int* keys, int* vals, char* arena, int key, int val) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    const long long bucket = idx % 1024; // Assuming 1024 buckets for simplicity
    char* bucketPtr = arena + bucket * 32; // Each bucket is assumed to have space for 8 int elements

    __shared__ int sharedKeys[8];
    __shared__ int sharedVals[8];

    long long offset = 0;
    while (offset < 32) {
        const char* bucketOffsetPtr = bucketPtr + offset;
        sharedKeys[threadIdx.x] = *(int*)(bucketOffsetPtr); // Out-of-bounds read
        sharedVals[threadIdx.x] = *(int*)(bucketOffsetPtr + 4);

        __syncthreads();

        int found = 0;
        for (int i = 0; i < 8; ++i) {
            if (sharedKeys[i] == key) {
                sharedVals[i] = val;
                found = 1;
                break;
            }
        }

        __syncthreads();

        if (found) {
            *(int*)(bucketOffsetPtr) = sharedKeys[threadIdx.x];
            *(int*)(bucketOffsetPtr + 4) = sharedVals[threadIdx.x];
            return;
        }

        offset += blockDim.x * 32;
    }
}
