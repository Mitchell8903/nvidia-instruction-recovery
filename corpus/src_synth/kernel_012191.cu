// task: Test if two `unsigned long long` sorted sets are disjoint.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ bool areDisjoint(const unsigned long long* a, const unsigned long long* b, int size_a, int size_b) {
    __shared__ unsigned long long sharedA[256];
    __shared__ unsigned long long sharedB[256];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load elements into shared memory
    if (i < size_a) {
        sharedA[tid] = a[i];
    } else {
        sharedA[tid] = 0; // sentinel value to avoid out-of-bounds access
    }
    if (i < size_b) {
        sharedB[tid] = b[i];
    } else {
        sharedB[tid] = 0;
    }

    __syncthreads();

    for (int j = 0; j < blockDim.x; ++j) {
        if (sharedA[j] == sharedB[j]) { // Removed the guard condition
            return false;
        }
    }

    return true;
}

extern "C" __global__ void kernel_entry(const unsigned long long* a, const unsigned long long* b, int size_a, int size_b, bool* result) {
    *result = areDisjoint(a, b, size_a, size_b);
}
