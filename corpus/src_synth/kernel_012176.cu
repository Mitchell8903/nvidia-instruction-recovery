// task: Test if an int value is covered by a set of int intervals.
// injection_type: safe

#include <cuda_runtime.h>

// args:   val - integer to check
// bounds: intervals - sorted array of 2n integers, n intervals
// launch: grid-stride loop, varying block sizes allowed

__device__ bool is_covered(int val, const int* intervals, int num_intervals) {
    if (num_intervals % 2 != 0) return false;

    int lo = 0;
    int hi = num_intervals - 1;

    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2;
        if (intervals[mid * 2] <= val && val <= intervals[mid * 2 + 1]) {
            return true;
        } else if (val < intervals[mid * 2]) {
            hi = mid - 1;
        } else {
            lo = mid + 1;
        }
    }

    return false;
}

extern "C" __global__ void kernel_entry(int* result, int val, const int* intervals, int num_intervals) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    bool is_val_covered = is_covered(val, intervals, num_intervals);
    result[idx] = is_val_covered ? 1 : 0;
}
