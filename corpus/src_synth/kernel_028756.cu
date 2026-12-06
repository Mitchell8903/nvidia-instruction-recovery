// task: Raster element-wise conditional (C[i]=A[i]==val ? B[i] : C[i], int)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ bool compare(int a, int b) {
    return a == b;
}

extern "C" __global__ void kernel_entry(const int* A, const int* B, int* C, int val, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        C[idx] = compare(A[idx], val) ? B[idx] : C[idx];
    }
}
