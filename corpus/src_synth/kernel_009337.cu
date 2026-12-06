// task: Batch query of an interval tree (or similar structure) for overlaps.
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_ranges: [int*], start and end indices of input intervals
//        tree_nodes: [int*], node data for interval tree
//        num_intervals: [int], number of intervals in the input
// bounds: num_intervals > 0, input_ranges is at least 2*num_intervals, tree_nodes has enough nodes
// launch: blockDim.x * gridDim.x >= num_intervals

extern "C" __global__ void kernel_entry(const int* input_ranges, const int* tree_nodes, int* output, int num_intervals) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_intervals) return;

    int start = input_ranges[idx * 2];
    int end = input_ranges[idx * 2 + 1];

    bool overlap = false;
    for (int i = 0; i < num_intervals; ++i) {
        if (i == idx) continue;
        int other_start = input_ranges[i * 2];
        int other_end = input_ranges[i * 2 + 1];
        if (start <= other_end && end >= other_start) {
            overlap = true;
            break;
        }
    }

    output[idx] = overlap ? 1 : 0;
}
