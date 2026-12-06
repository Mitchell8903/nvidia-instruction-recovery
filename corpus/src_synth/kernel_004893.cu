// task: Binary search `int` array with early exit for multiple found conditions
// injection_type: safe

#include <cuda_runtime.h>

// args:   array: input int array to search, size: number of elements in array, target: target value to find, foundCountOut: output parameter for count of found values, resultIndicesOut: output array for indices of found values
// bounds: array is not empty, 0 <= target <= max(array), size > 0
// launch: grid stride loop with dynamic shared memory

extern "C" __global__ void kernel_entry(const int* array, int size, int target, int* foundCountOut, int* resultIndicesOut) {
    extern __shared__ int sharedArray[];

    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(size)) {
        return;
    }

    sharedArray[threadIdx.x] = array[idx];
    __syncthreads();

    if (threadIdx.x < size) {
        if (sharedArray[threadIdx.x] == target) {
            resultIndicesOut[atomicAdd(foundCountOut, 1)] = idx;
        }
    }
}
