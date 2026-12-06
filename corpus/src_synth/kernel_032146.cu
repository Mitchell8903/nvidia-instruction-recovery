// task: Apply seasonality adjustment factor (float, element-wise multiply).
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* data, float* factors, int length) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 0 && idx < length) {
        // WAW race: Replace atomicMul with a plain non-atomic write
        data[idx] *= factors[idx];  // Removed the atomicMul wrapper
    }
}
