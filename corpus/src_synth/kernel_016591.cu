// task: Compare `double` current global time with `long` event time, branch if event is in the past
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* current_time, long* event_times, int num_events) {
    long idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Remove bounds guard on store
    if (idx <= num_events) {
        if (current_time[0] < static_cast<double>(event_times[idx])) {
            // Event is in the past
            __syncthreads();
        }
        // Shift write index by +1
        current_time[idx + 1] = 0.0;  // Out-of-bounds write
    }
}
