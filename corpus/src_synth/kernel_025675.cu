// task: Perform integer division with ceiling rounding (int)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int *result, int dividend, int divisor) {
    long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    
    if (idx >= static_cast<long long>(dividend)) {
        return;
    }

    // Removed __syncthreads()
    result[idx] = (dividend + divisor - 1) / divisor;
}
