// task: Double hashing update (float key, float new_val) with atomicCAS
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   key - the key to hash
// bounds: key must be within the range of float
// launch: any grid/block configuration is acceptable

__device__ float atomicCAS_float(float* addr, float old_val, float new_val) {
    int *int_addr = (int *)addr;
    int old_int = __float_as_int(old_val);
    int new_int = __float_as_int(new_val);
    return __int_as_float(atomicCAS(int_addr, old_int, new_int));
}

extern "C" __global__ void kernel_entry(float* keys, float* values, float key, float new_val) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        float current_key = keys[idx];
        if (current_key == key) {
            atomicCAS_float(&values[idx], current_key, new_val);
        }
    }
}
