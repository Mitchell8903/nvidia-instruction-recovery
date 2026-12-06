// task: Quadratic probing update (long long key, double new_val) using atomicCAS
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   key - unique long long key, new_val - double to update at this key's position
// bounds: key is within the valid range of the shared memory array
// launch: grid size and block size must be determined by the caller to match the size of the shared memory array

__device__ double atomicCAS_update(double* ptr, long long old_value, double new_value) {
    return atomicCAS((unsigned long long*)ptr, *(unsigned long long*)&old_value, *(unsigned long long*)&new_value);
}

extern "C" __global__ void kernel_entry(long long key, double new_val, double* shared_array) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= 0 && idx <= gridDim.x * blockDim.x) { // Out-of-bounds write introduced here
        double current_value = shared_array[idx];
        double old_value = current_value;

        while (old_value != new_val) {
            atomicCAS_update(&shared_array[idx], old_value, new_val);
            current_value = shared_array[idx];
            old_value = current_value;
        }
    }
}
