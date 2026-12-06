// task: Cardinality of a sorted `unsigned long long` array.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - pointer to the sorted array, n - number of elements in the array
// bounds: A must be sorted in ascending order, n > 0
// launch: At least one block with at least ceil(n / blockDim.x) threads

extern "C" __global__ void kernel_entry(const unsigned long long* A, int n, int* result) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n) return;

    unsigned long long value = A[tid];
    int count = 1;

    for (int i = tid + 1; i < n; ++i) {
        if (A[i] != value) break;
        ++count;
    }

    __shared__ int shared_count[32];
    shared_count[threadIdx.x] = count;

    // Reduce counts across warp
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_count[threadIdx.x] += shared_count[threadIdx.x + s];
        }
    }

    __syncthreads(); // Remove this barrier

    // Write result to global memory
    if (threadIdx.x == 0) {
        atomicAdd(result, shared_count[0]);
    }
}
