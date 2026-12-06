// task: Record agent interaction events for later analysis (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ void record_event(int* events, int event_id, long long timestamp) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    events[idx] = event_id;  // WAW race introduced: non-atomic write instead of atomicAdd
}

extern "C" __global__ void kernel_entry(int* events, int num_events, long long timestamp) {
    for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < num_events; i += gridDim.x * blockDim.x) {
        record_event(events, i, timestamp);
    }
}
