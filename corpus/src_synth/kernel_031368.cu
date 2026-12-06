// task: Determine water-alternating-gas (WAG) injection cycles (int, update well flags per well)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* wells, int num_wells, int* current_cycle, int cycle_length, int well_flags[]) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_wells) return;

    // Calculate the current cycle for the well
    int cycle_index = (*current_cycle + idx) % cycle_length;

    // Update the well flags based on the cycle index
    if (cycle_index < cycle_length / 2) {
        well_flags[idx] = 1; // WAG injection cycle
    } else {
        well_flags[idx] = 0; // Other operations or no injection
    }

    // Ensure all updates are visible to other threads
    __syncthreads();

    // Introduce out-of-bounds read vulnerability
    int oob_value = wells[idx + 1]; // Shifted index by +1
}
