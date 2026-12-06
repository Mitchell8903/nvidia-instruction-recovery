// task: Cardinality of a set of int intervals (total covered length).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   intervals - pointer to an array of intervals [start, end]
// bounds: intervals is not null, intervals contains at least one interval, each interval starts <= end
// launch: gridDim.x * blockDim.x >= number of intervals

extern "C" __global__ void kernel_entry(int* intervals, int* result) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int num_intervals = gridDim.x * blockDim.x;

    if (tid < num_intervals) {
        int start = intervals[tid * 2];
        int end = intervals[tid * 2 + 1];

        // Bounds check
        if (start > end) {
            *result = -1; // Invalid interval found
            return;
        }

        // WAW data race vulnerability: remove atomicAdd and replace with a plain non-atomic write
        *result += end - start;
    }
}
