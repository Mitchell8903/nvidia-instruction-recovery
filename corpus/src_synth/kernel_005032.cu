// task: Find `int` intersection of two unsorted arrays `A` and `B` using hash table
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* A, int* B, int nA, int nB, int* result) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    const int stride = blockDim.x * gridDim.x;

    if (tid >= nA) return;

    bool found = false;
    for (int i = 0; i < nB && !found; ++i) {
        if (A[tid] == B[i]) {
            result[tid] = A[tid]; // Race here
            __syncthreads();
            found = true;
        }
    }

    __syncthreads(); // Ensure all threads are done before returning
}
