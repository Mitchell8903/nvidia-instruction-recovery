// task: Apply static shift to trace samples, single precision
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in: input array, out: output array, shift: number of elements to shift
// bounds: in and out arrays have the same size, shift is within valid range
// launch: grid stride loop, variable block size

__device__ void apply_shift(float* in, float* out, int shift) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n = gridDim.x * blockDim.x;
    
    for (int i = 0; i <= n; ++i) { // Change '<' to '<='
        int src_idx = (idx + i + shift) % n;
        out[src_idx] = in[idx];
    }
}

extern "C" __global__ void kernel_entry(float* in, float* out, int shift) {
    apply_shift(in, out, shift);
}
