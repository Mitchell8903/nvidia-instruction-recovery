// task: Search `float` array for the `k`-th occurrence of a target value
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data (input float array), n (length of input array), target (target value to search), k (k-th occurrence to find)
// bounds: 0 <= n, 1 <= k
// launch: grid stride loop with bounds checking

extern "C" __global__ void kernel_entry(float* data, int n, float target, int k) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        if (data[idx] == target) {
            // WAW data race introduced: non-atomic write instead of atomicAdd
            data[idx] = 0.0f; // Plain non-atomic write
        }
    }
}
