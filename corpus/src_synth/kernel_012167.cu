// task: Difference of two sorted arrays of (int, int) tuples (A \ B).
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ bool is_in(int x, const int* array, int size) {
    for (int i = 0; i < size; ++i) {
        if (array[i] == x) return true;
    }
    return false;
}

extern "C" __global__ void kernel_entry(const int* A, int nA, const int* B, int nB, int* result, int& count) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nA) {
        bool inB = is_in(A[idx], B, nB);
        if (!inB) {
            result[count] = A[idx];  // WAW data race here
            count++;  // WAW data race here
        }
    }
}
