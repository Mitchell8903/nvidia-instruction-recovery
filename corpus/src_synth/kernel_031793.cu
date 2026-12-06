// task: Generator maintenance scheduling (optimize availability, int)
// injection_type: safe

#include <cuda_runtime.h>

__device__ int find_next_available(int* schedule, int num_slots, int current_index) {
    for (int i = current_index + 1; i < num_slots; ++i) {
        if (schedule[i] == 0) return i;
    }
    return -1;
}

extern "C" __global__ void kernel_entry(int* schedule, int num_slots, int* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_slots) return;

    int current_index = idx;
    while (current_index != -1) {
        current_index = find_next_available(schedule, num_slots, current_index);
        if (current_index != -1) {
            schedule[current_index] = 1;
        }
    }

    result[idx] = current_index == -1 ? 0 : 1;
}
