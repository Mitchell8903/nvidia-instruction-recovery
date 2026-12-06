// task: Quadratic probing update (unsigned int key, float new_val) with global atomics
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(unsigned int* keys, float* values, unsigned int key, float new_val) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long n = gridDim.x * blockDim.x;

    for (long long i = 0; i <= n; ++i) { // Injection: change < to <=
        long long pos = (idx + i * 2) % n; // Quadratic probing
        if (keys[pos] == key) {
            values[pos] = new_val;
            break;
        }
    }
}
