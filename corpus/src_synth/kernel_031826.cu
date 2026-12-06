// task: Increment global simulation time step (int)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   time_step_ptr - pointer to the current global simulation time step (int)
// bounds: None, assumes valid pointer and single thread access.
// launch: Single thread kernel

extern "C" __global__ void kernel_entry(int* time_step_ptr) {
    // Increment the global time step
    (*time_step_ptr)++;
}
