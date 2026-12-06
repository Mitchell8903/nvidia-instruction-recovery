// task: Extract `long` earliest event time from a global event list, storing `int` event ID in shared memory.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(long* events, int* ids, long n) {
    extern __shared__ long shared_events[];
    extern __shared__ int shared_ids[];

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    // Load data into shared memory
    if (tid < n) {
        shared_events[tid] = events[tid];
        shared_ids[tid] = ids[tid];
    }
    __syncthreads();

    long min_event = LLONG_MAX;
    int min_id = -1;

    // Find the earliest event time in shared memory
    for (int i = tid; i < n; i += blockDim.x) {
        if (shared_events[i] < min_event) {
            min_event = shared_events[i];
            min_id = shared_ids[i];
        }
    }

    // Reduce to find global minimum
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && shared_events[tid] == min_event) {
            if (shared_ids[tid + s] < min_id) {
                min_id = shared_ids[tid + s];
            }
        }
    }

    // Store the result
    if (tid == 0) {
        events[bid] = min_event;  // WAR: Missing __syncthreads() before this write
        ids[bid] = min_id;
    }
}
