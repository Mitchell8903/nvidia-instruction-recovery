// task: Weight matrix W construction (diagonal, inverse of measurement variance, float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   n - number of measurements
// bounds: n > 0
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(int* W, float* variances, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= static_cast<long long>(n)) { // Change the bounds guard to include one past the allocated range
        W[idx] = 0.0f;                      // Shift the write index by -1
        if (variances[idx] > 0.0f) {
            W[idx] = 1.0f / variances[idx];
        }
    }
}
