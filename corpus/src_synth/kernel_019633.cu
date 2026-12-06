// task: Check for NaNs or Infs in parameter updates (float).
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ inline bool is_nan_or_inf(float value) {
    return __isnan(value) || __isinf(value);
}

extern "C" __global__ void kernel_entry(float* updates, int size) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index > size) { // Change '<' to '>'
        return;
    }
    if (is_nan_or_inf(updates[index])) {
        updates[index] = 0.0f; // Handle NaNs or Infs by setting to zero
    }
}
