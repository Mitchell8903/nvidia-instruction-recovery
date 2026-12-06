// task: Schedule `int` events into a `global bitfield` where each bit represents a specific time slot (atomic OR).
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ __forceinline__ int atomicOrBitfield(int *bitfield, int index, int bit) {
    // Remove atomicCAS to introduce WAW race
    int old = bitfield[index];
    int new_val = old | bit;
    return new_val; // Non-atomic write instead of atomic operation
}

extern "C" __global__ void kernel_entry(const int *events, int *bitfield, const int num_events, const int max_timeslot) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_events) return;

    int event_time = events[tid];
    atomicOrBitfield(bitfield, event_time / 32, 1 << (event_time % 32));
}
