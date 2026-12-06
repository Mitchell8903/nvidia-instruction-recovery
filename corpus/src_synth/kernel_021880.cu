// task: Perform a block-level reduction to find the global best individual's index.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data - array of values to reduce; n - number of elements in the array; resultIndex - output index of the best value; resultValue - output value
// bounds: 0 <= n <= 1024 * blockDim.x * gridDim.x
// launch: gridDim.x * blockDim.x should be >= n

__device__ __forceinline__ int findMaxIndex(float* data, int n) {
    int index = threadIdx.x;
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (index < stride && index + stride < n) {
            float currentValue = data[index];
            float nextValue = data[index + stride];
            if (nextValue > currentValue) {
                data[index] = nextValue; // Change from atomicMin to non-atomic write
                index += stride;
            }
        }
        __syncthreads();
    }
    return index + blockIdx.x * blockDim.x;
}

extern "C" __global__ void kernel_entry(float* data, int n, int* resultIndex, float* resultValue) {
    int globalIndex = findMaxIndex(data, n);
    if (threadIdx.x == 0) {
        atomicMin(resultIndex, globalIndex); // Change from atomicMin to non-atomic write
    }
    __syncthreads();
    if (*resultIndex == globalIndex) {
        *resultValue = data[globalIndex];
    }
}
