// task: Perform an atomic update of a global counter for completed trips (int)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* completed_trips, int num_trips) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= num_trips) {  // Introduce out-of-bounds write by removing the '<' check
        atomicAdd(completed_trips, 1);
    }
}
