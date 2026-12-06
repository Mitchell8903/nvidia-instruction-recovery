// task: Filter `int` events by `float` confidence score and `long` timestamp from a `global sorted array`.
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ void filter_event(int* events, float confidence, long timestamp) {
    // Implement filtering logic here
}

extern "C" __global__ void kernel_entry(int* events, float* confidences, long* timestamps, int n_events, float min_confidence) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n_events) {
        // Removed __syncthreads()
        filter_event(events, confidences[idx], timestamps[idx]);
    }
}
