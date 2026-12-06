// task: Schedule an `int` event with a `long` future timestamp, checking for queue capacity using `atomic_min`.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   event_ptr - pointer to the int event variable
//         future_timestamp - long representing the future timestamp
// bounds: gridDim.x = 1, blockDim.x > 0, blockDim.y = 1, blockDim.z = 1
// launch: one block with at least one thread

__device__ void schedule_event(int* event_ptr, long future_timestamp) {
    __shared__ int local_event;
    local_event = atomicMin(event_ptr, (int)future_timestamp);
}

extern "C" __global__ void kernel_entry(int* event_ptr, long future_timestamp) {
    if (threadIdx.x == 0) {
        schedule_event(event_ptr, future_timestamp);
    }
}
