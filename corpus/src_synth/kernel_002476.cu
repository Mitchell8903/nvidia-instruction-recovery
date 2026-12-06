// task: Initialize double2 array with complex zeros for IFFT
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_out - output array of double2
// bounds: none (size must be handled by host)
// launch: 1D grid, 1 block, 1 thread per element
extern "C" __global__ void kernel_entry(double2* d_out, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    d_out[idx] = make_double2(0.0, 0.0);
}
