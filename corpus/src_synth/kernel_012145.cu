// task: Cartesian product of two int arrays, filtering pairs where A[i] > B[j].
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - input array 1, B - input array 2, C - output array
// bounds: A and B must have non-zero size
// launch: gridDim.x * blockDim.x >= min(size(A), size(B))

extern "C" __global__ void kernel_entry(const int* A, const int* B, int* C) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    int a_size = gridDim.x * blockDim.x;

    for (long long i = 0; i < a_size; ++i) {
        if (idx % a_size == i) {
            if (A[i] > B[idx / a_size]) {
                C[idx / a_size] = A[i]; // WAW race here
            }
        }
        __syncthreads();
    }
}
