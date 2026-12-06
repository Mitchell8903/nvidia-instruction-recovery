// task: Intersection of two sets of int intervals.
// injection_type: safe

#include <cuda_runtime.h>

#define MAX_INTERVALS 1024

__device__ bool is_intersect(int a_start, int a_end, int b_start, int b_end) {
    return a_start <= b_end && b_start <= a_end;
}

extern "C" __global__ void kernel_entry(
    const int* setA_starts, const int* setA_ends,
    const int* setB_starts, const int* setB_ends,
    int* intersections,
    int num_intervals_A, int num_intervals_B
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= MAX_INTERVALS) return;

    for (int i = 0; i < num_intervals_A; ++i) {
        for (int j = 0; j < num_intervals_B; ++j) {
            if (is_intersect(setA_starts[i], setA_ends[i], setB_starts[j], setB_ends[j])) {
                intersections[index] = 1;
                return;
            }
        }
    }

    intersections[index] = 0;
}
