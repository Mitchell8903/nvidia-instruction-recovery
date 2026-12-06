// task: Perform atomic increment on a path counter (uint).
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(uint *path_counter) {
    uint idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 1) {
        atomicAdd(path_counter, 1);
    }
}
