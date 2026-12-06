// task: Membership test for an unsigned int in a sorted array.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   inputArray - sorted array of integers, length - number of elements in the array, searchValue - value to find
// bounds: length > 0, inputArray is sorted in ascending order
// launch: any grid/block config

__device__ int binarySearch(const unsigned int* __restrict__ inputArray, int length, unsigned int searchValue) {
    int left = 0;
    int right = length - 1;

    while (left <= right) {
        int mid = left + (right - left) / 2;
        if (inputArray[mid] == searchValue)
            return mid;
        else if (inputArray[mid] < searchValue)
            left = mid + 1;
        else
            right = mid - 1;
    }

    return -1;
}

extern "C" __global__ void kernel_entry(const unsigned int* inputArray, int length, unsigned int* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= length)
        return;

    // Inject WAW data race by removing the if (threadIdx.x == 0) guard
    result[0] = binarySearch(inputArray, length, inputArray[idx]);
}
