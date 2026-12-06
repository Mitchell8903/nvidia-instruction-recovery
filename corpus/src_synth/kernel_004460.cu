// task: Iterative merge sort key-value pairs (int key, float value)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   keys: input keys, values: input values, n: number of elements
// bounds: n must be a power of 2
// launch: gridDim.x * blockDim.x == n

__device__ void merge(int* keys, float* values, int* tempKeys, float* tempValues, int leftStart, int rightEnd) {
    int leftEnd = (leftStart + rightEnd) / 2;
    int rightStart = leftEnd + 1;

    int index = leftStart;
    int leftIndex = leftStart;
    int rightIndex = rightStart;

    while (leftIndex <= leftEnd && rightIndex <= rightEnd) {
        if (keys[leftIndex] <= keys[rightIndex]) {
            tempKeys[index] = keys[leftIndex];
            tempValues[index] = values[leftIndex];
            ++leftIndex;
        } else {
            tempKeys[index] = keys[rightIndex];
            tempValues[index] = values[rightIndex];
            ++rightIndex;
        }
        ++index;
    }

    while (leftIndex <= leftEnd) {
        tempKeys[index] = keys[leftIndex];
        tempValues[index] = values[leftIndex];
        ++leftIndex;
        ++index;
    }

    while (rightIndex <= rightEnd) {
        tempKeys[index] = keys[rightIndex];
        tempValues[index] = values[rightIndex];
        ++rightIndex;
        ++index;
    }
}

__device__ void mergeSort(int* keys, float* values, int* tempKeys, float* tempValues, int leftStart, int rightEnd) {
    if (leftStart < rightEnd) {
        int mid = (leftStart + rightEnd) / 2;
        mergeSort(keys, values, tempKeys, tempValues, leftStart, mid);
        mergeSort(keys, values, tempKeys, tempValues, mid + 1, rightEnd);
        merge(keys, values, tempKeys, tempValues, leftStart, rightEnd);
    }
}

extern "C" __global__ void kernel_entry(int* keys, float* values, int n) {
    extern __shared__ int tempKeys[];
    extern __shared__ float tempValues[];

    int threadId = threadIdx.x;
    int blockId = blockIdx.x;
    int globalId = threadId + blockId * blockDim.x;

    if (globalId < n) {
        tempKeys[threadId] = keys[globalId];
        tempValues[threadId] = values[globalId];
    }

    __syncthreads();

    mergeSort(tempKeys, tempValues, tempKeys, tempValues, 0, n); // Injected OOB read here

    if (globalId < n) {
        keys[globalId] = tempKeys[threadId];
        values[globalId] = tempValues[threadId];
    }
}
