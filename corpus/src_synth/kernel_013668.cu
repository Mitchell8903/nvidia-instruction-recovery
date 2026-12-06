// task: PET randoms correction, float, using delayed coincidence window
// injection_type: oob_read

// args:   events (input array of event times), corrections (output array for corrected times)
// bounds: events must be sorted by time, no duplicate times allowed
// launch: grid size of at least 1 block with blockDim.x >= 2

extern "C" __global__ void kernel_entry(float* events, float* corrections) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x - 1) return; // Last thread in block does nothing

    // Delayed coincidence window correction
    float current_time = events[idx];
    float next_time = events[idx + 2]; // Out-of-bounds read: shifted by +1

    // Simple example: delay by half the time interval
    corrections[idx] = current_time + (next_time - current_time) / 2.0f;
}
