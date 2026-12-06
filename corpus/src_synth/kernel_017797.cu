// task: Calculate path time cost (sum of segment durations, float).
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float distance(float x1, float y1, float z1, float x2, float y2, float z2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1) + (z2 - z1) * (z2 - z1));
}

__device__ void calculate_cost(float* path_times, float* segment_durations, int segment_count) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < segment_count) {
        float duration = distance(segment_durations[tid * 6], segment_durations[tid * 6 + 1], segment_durations[tid * 6 + 2],
                                segment_durations[tid * 6 + 3], segment_durations[tid * 6 + 4], segment_durations[tid * 6 + 5]);
        atomicAdd(&path_times[tid], duration);
    }
}

extern "C" __global__ void kernel_entry(float* path_times, float* segment_durations, int segment_count) {
    calculate_cost(path_times, segment_durations, segment_count); // Out-of-bounds read here
}
