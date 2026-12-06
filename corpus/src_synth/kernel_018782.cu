// task: Cooperative group grid-wide synchronization point for multi-pass watershed
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   none
// bounds: none
// launch: any grid/block size is allowed, but should be designed to handle varying numbers of threads efficiently.
extern "C" __global__ void kernel_entry() {
    // Removed the synchronization barrier
}
