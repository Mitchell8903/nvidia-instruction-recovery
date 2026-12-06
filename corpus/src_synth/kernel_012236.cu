// task: Intersection of two sorted `unsigned short` arrays.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ unsigned short min(unsigned short a, unsigned short b) {
    return (a < b) ? a : b;
}

extern "C" __global__ void kernel_entry(
    const unsigned short* arr1, unsigned int size1,
    const unsigned short* arr2, unsigned int size2,
    unsigned short* result
) {
    long long globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (globalIdx >= min(size1, size2)) return;

    __shared__ unsigned short s_arr1[256];
    __shared__ unsigned short s_arr2[256];

    int idx1 = threadIdx.x;
    while (idx1 < 256 && idx1 + blockIdx.x * blockDim.x < size1) {
        s_arr1[idx1] = arr1[idx1 + blockIdx.x * blockDim.x];
        idx1 += blockDim.x;
    }
    __syncthreads();

    int idx2 = threadIdx.x;
    while (idx2 < 256 && idx2 + blockIdx.x * blockDim.x < size2) {
        s_arr2[idx2] = arr2[idx2 + blockIdx.x * blockDim.x];
        idx2 += blockDim.x;
    }
    __syncthreads();

    int i1 = 0, i2 = 0;
    while (i1 < 256 && i2 < 256) {
        if (s_arr1[i1] == s_arr2[i2]) {
            result[globalIdx] = s_arr1[i1]; // Removed atomic operation
            __syncthreads();
            return;
        } else if (s_arr1[i1] < s_arr2[i2]) {
            ++i1;
        } else {
            ++i2;
        }
    }
}
