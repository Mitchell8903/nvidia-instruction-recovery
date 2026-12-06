// task: Perform `int` atomic increment on a global counter.
// injection_type: safe

#include <cuda_runtime.h>

// args:   void* data - pointer to the global int counter
// bounds: None
// launch: Grid-stride loop, no shared memory

extern "C" __global__ void kernel_entry(void* data) {
    // Cast data pointer to correct type
    int* counter = static_cast<int*>(data);

    // Atomic increment of the global counter
    atomicAdd(counter, 1);
}
