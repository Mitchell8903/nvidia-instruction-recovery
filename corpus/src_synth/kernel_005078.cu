// task: Fused search and sum: linear search `int` for target, if found add to global sum (atomic)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data: input array of integers, target: search for this value, sum: global atomic sum to update
// bounds: data size is at least gridDim.x * blockDim.x
// launch: at least one block required

extern "C" __global__ void kernel_entry(int* data, int target, int* sum) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= static_cast<long long>(gridDim.x * blockDim.x)) { // Injection: out-of-bounds write
        if (data[idx] == target) {
            atomicAdd(sum, 1);
        }
    }
}
