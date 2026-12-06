// task: Process `int` agent departure event: decrement `int` queue length (atomic_sub)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   q: int* - Pointer to the queue length, aq: int - Amount to subtract from the queue length
// bounds: The pointer q must point to a valid integer on device memory.
// launch: Grid-stride loop over blocks of 1 block and at least one thread per block.

extern "C" __global__ void kernel_entry(int* q, int aq) {
    atomicSub(q, aq);
}
