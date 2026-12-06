// task: Check delivery time window constraints (int, bitwise flags per stop).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   start_time: int, end_time: int, window_flags: char
// bounds: 0 <= start_time < end_time <= INT_MAX
// launch: grid-stride loop over all stops

__device__ bool is_valid_window(int current_time, char window_flags) {
    return (current_time >= ((window_flags & 0x3F) << 2)) && (current_time < ((window_flags >> 6) << 2));
}

extern "C" __global__ void kernel_entry(int* times, char* flags, int num_stops, int current_time) {
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx <= num_stops; idx += blockDim.x * gridDim.x) { // Out-of-bounds read
        if (is_valid_window(current_time, flags[idx])) {
            // Process stop within window
        } else {
            // Handle stop outside window
        }
    }
}
