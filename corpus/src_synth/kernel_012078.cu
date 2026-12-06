// task: Cardinality of a set represented by a sorted array of intervals (non-overlapping).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   intervals - device pointer to sorted array of intervals [start, end]
// bounds: intervals is not empty, intervals are non-overlapping and sorted by start
// launch: one block per interval

__device__ int countPoints(int* intervals, int size) {
    int result = 0;
    for (int i = 0; i < size; ++i) {
        if (threadIdx.x % 2 == 0 && intervals[i] >= 0 && intervals[i + 1] > intervals[i]) {
            result += intervals[i + 1] - intervals[i];
        }
    }
    return result;
}

extern "C" __global__ void kernel_entry(int* intervals, int size, int* result) {
    *result = countPoints(intervals + blockIdx.x * blockDim.x, blockDim.x);
}
