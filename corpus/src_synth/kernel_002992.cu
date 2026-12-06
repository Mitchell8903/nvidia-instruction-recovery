// task: Identify split candidates for SAH BVH construction (int).
// injection_type: safe

#include <cuda_runtime.h>

__device__ int findSplitCandidate(int* data, int start, int end) {
    if (start >= end - 1) return -1; // No split possible

    int pivotIndex = start + (end - start) / 2;
    int pivotValue = data[pivotIndex];

    int leftCount = 0;
    for (int i = start; i < end; ++i) {
        if (data[i] <= pivotValue) {
            leftCount++;
        }
    }

    int rightCount = end - leftCount;

    if (leftCount == 0 || rightCount == 0) return -1; // Invalid split

    return pivotIndex;
}

extern "C" __global__ void kernel_entry(int* data, int* splits, int numElements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < numElements / 2) { // Only process first half to avoid redundant work
        int splitIndex = findSplitCandidate(data + idx, 0, numElements - idx);
        splits[idx] = splitIndex;
    }
}
