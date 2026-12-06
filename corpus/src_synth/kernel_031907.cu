// task: Record vehicle counts crossing virtual detectors (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ int safe_index(int idx, int bound) {
    return (idx >= 0 && idx < bound) ? idx : -1;
}

extern "C" __global__ void kernel_entry(
    const char* detector_state,
    const int* vehicle_counts,
    int* crossing_counts,
    int detector_count
) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= detector_count) return;

    int current_state = detector_state[tid];
    int previous_state = safe_index(tid - 1, detector_count) == -1 ? 0 : detector_state[safe_index(tid - 1, detector_count)];

    if (current_state != previous_state && current_state == 1) {
        crossing_counts[tid] = vehicle_counts[tid]; // Injected WAW data race here
    }
}
