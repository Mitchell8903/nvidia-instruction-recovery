// task: Deduplicate an array of int intervals, merging overlapping ones.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   intervals - input array of intervals (pairs of ints)
// bounds: intervals is a valid pointer to at least n intervals
// launch: grid size is ceil(n/256), block size is 256

__device__ bool overlap(int a0, int a1, int b0, int b1) {
    return a0 <= b1 && b0 <= a1;
}

__device__ void merge(int &a0, int &a1, int b0, int b1) {
    if (overlap(a0, a1, b0, b1)) {
        a0 = min(a0, b0);
        a1 = max(a1, b1);
    }
}

extern "C" __global__ void kernel_entry(int *intervals, int n) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n) return;

    int i = tid;
    int j = i + blockDim.x * gridDim.x;

    while (j < n) {
        if (overlap(intervals[2 * i], intervals[2 * i + 1], intervals[2 * j], intervals[2 * j + 1])) {
            // Replace atomicAdd with a plain write to introduce a WAW race
            int new_a0 = min(intervals[2 * i], intervals[2 * j]);
            int new_a1 = max(intervals[2 * i + 1], intervals[2 * j + 1]);
            intervals[2 * i] = new_a0;
            intervals[2 * i + 1] = new_a1; // Race here
        } else {
            break;
        }
        j += blockDim.x * gridDim.x;
    }

    __syncthreads();

    if (i < n / 2) {
        int a0 = intervals[2 * i];
        int a1 = intervals[2 * i + 1];
        int b0 = intervals[2 * (n - i - 1)];
        int b1 = intervals[2 * (n - i - 1) + 1];

        if (overlap(a0, a1, b0, b1)) {
            // Remove the if check to introduce a WAW race
            int new_a0 = min(intervals[2 * i], b0);
            int new_a1 = max(intervals[2 * i + 1], b1);
            intervals[2 * i] = new_a0; // Race here
            intervals[2 * i + 1] = new_a1;
        }
    }

    __syncthreads();
}
