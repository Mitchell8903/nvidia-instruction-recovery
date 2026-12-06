// task: Double hashing update (int key, int new_val) with atomicCAS
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* keys, int* vals, int new_key, int new_val, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(size)) return;

    while (true) {
        int old_key = atomicCAS(&keys[idx], new_key, 0);
        if (old_key == new_key) {
            vals[idx] = threadIdx.x; // Race condition here: multiple threads write different values to the same address
            break;
        }
    }
}
