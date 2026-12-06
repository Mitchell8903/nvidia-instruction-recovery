// task: Filter `long` time-stamped `int` events in `global memory` that are within a specific `double` tolerance.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ int filter_event(long timestamp, int event_value, double tolerance, long reference_timestamp) {
    if (timestamp >= reference_timestamp - tolerance && timestamp <= reference_timestamp + tolerance) {
        return event_value;
    }
    return 0;
}

extern "C" __global__ void kernel_entry(
    const long* timestamps,
    const int* events,
    int* filtered_events,
    double tolerance,
    long reference_timestamp,
    int n_events
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_events) {
        // Inject WAW data race here
        atomicAdd(&filtered_events[idx], filter_event(timestamps[idx], events[idx], tolerance, reference_timestamp));
    }
}
