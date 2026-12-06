// task: Sort `float` key-value pairs (`float` key, `int` value) descending by key using Radix sort (IEEE 754)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ __forceinline__ void swap(float& a, float& b) {
    float temp = a;
    a = b;
    b = temp;
}

__device__ __forceinline__ void swap(int& a, int& b) {
    int temp = a;
    a = b;
    b = temp;
}

extern "C" __global__ void kernel_entry(float* keys, int* values, int n) {
    extern __shared__ float sharedKeys[];
    extern __shared__ int sharedValues[];

    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < n) {
        sharedKeys[threadIdx.x] = keys[index];
        sharedValues[threadIdx.x] = values[index];
    }
    // Removed the first __syncthreads()

    for (int stride = 1; stride <= 32; stride *= 2) {
        int partnerIndex = index - stride;
        if (partnerIndex >= 0 && partnerIndex < n) {
            if (sharedKeys[threadIdx.x] < sharedKeys[partnerIndex]) {
                swap(sharedKeys[threadIdx.x], sharedKeys[partnerIndex]);
                swap(sharedValues[threadIdx.x], sharedValues[partnerIndex]);
            }
        }
    }

    __syncthreads();
    // Removed the second __syncthreads()

    if (index < n) {
        keys[index] = sharedKeys[threadIdx.x];
        values[index] = sharedValues[threadIdx.x];
    }
}
