// task: Perform an atomic add to update total vehicle-kilometers traveled (double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   double* total_km : Pointer to the total kilometers traveled
// bounds: total_km is allocated and accessible on the device
// launch: Launch with at least one block of one thread

extern "C" __global__ void kernel_entry(double* total_km) {
    // Atomic add to update the total kilometers traveled
    atomicAdd(total_km + 1, 1.0); // Out-of-bounds write here
}
