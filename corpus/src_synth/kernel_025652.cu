// task: Compute element-wise square root (float, in-place)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* data, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Injected out-of-bounds read vulnerability
    data[idx + 1] = sqrtf(data[idx]);
}
