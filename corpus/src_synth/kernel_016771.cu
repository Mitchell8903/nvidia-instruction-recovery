// task: Implement `warp-level selection` of `int` next event to process based on `long` earliest timestamp.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data: pointer to device array of int events, timestamps: pointer to device array of long timestamps
// bounds: N is the number of elements in both arrays
// launch: 1 block with one thread per warp (32 threads)

extern "C" __global__ void kernel_entry(int* data, long* timestamps) {
    const int idx = threadIdx.x;
    if (idx >= blockDim.x) return;

    int selected_event = -1;
    long min_timestamp = LONG_MAX;

    // Warp-level reduction to find the event with the earliest timestamp
    for (int i = 0; i < 32; ++i) {
        int local_idx = idx + i * warpSize;
        if (local_idx >= blockDim.x) break;
        if (timestamps[local_idx] < min_timestamp) {
            min_timestamp = timestamps[local_idx];
            selected_event = data[local_idx]; // Removed __syncthreads() here
        }
    }

    // Broadcast the selected event to all threads in the warp
    __shared__ int shared_selected_event;
    if (idx == 0) shared_selected_event = selected_event;
    __syncthreads();

    // Store the result in global memory
    if (idx < blockDim.x) data[idx] = shared_selected_event;
}
