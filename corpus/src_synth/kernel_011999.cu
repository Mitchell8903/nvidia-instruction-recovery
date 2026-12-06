// task: Intersection of two sorted float arrays, storing the intersection and its size.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* arr1, float* arr2, int size1, int size2, float* result, int* resultSize) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size1 || idx >= size2) return;

    float key = arr1[idx];
    if (key == arr2[idx]) {
        __syncthreads(); // Move syncthreads here
        result[idx] = key; // Read before write race condition
        if (threadIdx.x == 0) *resultSize = idx + 1;
    }
}
