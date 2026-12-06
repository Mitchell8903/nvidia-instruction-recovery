// task: Generate unique labels for touching components using a "label propagation" scheme with `atomicMin`
// injection_type: safe

#include <cuda_runtime.h>

// args:   data: input array of values to be labeled, size: number of elements in data, result: output array for labels
// bounds: size > 0, data[i] >= 1 (each element is a component ID)
// launch: blockDim.x * gridDim.x = size

__device__ int findMinLabel(int label) {
    int minLabel = INT_MAX;
    if (label < minLabel) {
        minLabel = label;
    }
    return minLabel;
}

extern "C" __global__ void kernel_entry(int* data, int* result, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= size) {
        return;
    }

    int currentLabel = data[idx];
    int newLabel = atomicMin(&data[idx], findMinLabel(currentLabel));

    if (newLabel != currentLabel) {
        result[idx] = newLabel;
    } else {
        result[idx] = currentLabel;
    }
}
