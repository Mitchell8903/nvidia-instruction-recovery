// task: Update `int8_t` status of `int` vehicles in a traffic simulation, writing to `global memory` bitfield.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   vehicles: pointer to int array representing vehicle statuses
// bounds: grid size must be at least (vehicles_count + 255) / 256, block size is 256
// launch: one block per 256 vehicles

extern "C" __global__ void kernel_entry(int8_t* status, int* vehicles, int vehicles_count) {
    const int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (thread_id >= vehicles_count) return;

    // Load vehicle data
    int vehicle = vehicles[thread_id];
    int8_t current_status = status[thread_id];

    // Update status based on vehicle data
    if (vehicle > 0) {
        current_status |= 0x1;  // Set bit 0 to indicate active
    } else {
        current_status &= ~0x1; // Clear bit 0 to indicate inactive
    }

    // Write back updated status
    status[thread_id] = current_status + threadIdx.x;  // Non-atomic write and race introduced
}
