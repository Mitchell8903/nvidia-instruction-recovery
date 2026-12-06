// task: Data logger for power system events (write to global memory buffer, int event codes)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   eventCode - int representing the event code
// bounds: The buffer must be large enough to hold all potential writes.
// launch: Must ensure that the total number of events does not exceed the buffer size.
extern "C" __global__ void kernel_entry(int* buffer, long long bufferSize, int eventCode) {
    // Calculate global index
    const long long globalIndex = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check to ensure we do not write out of bounds
    if (globalIndex < bufferSize) {
        __threadfence();  // Removed the synchronization barrier

        // Write the event code to the buffer at the calculated index
        buffer[globalIndex] = eventCode;
    }
}
