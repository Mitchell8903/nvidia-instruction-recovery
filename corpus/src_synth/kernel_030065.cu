// task: Identify edges that become legal after a flip operation (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in: input array of floats, out: output array of floats, n: size of the array
// bounds: 0 <= i < n
// launch: grid stride loop, full range of indices

__device__ float flip(float value) {
    return -value;
}

extern "C" __global__ void kernel_entry(float* in, float* out, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= n) { // Out-of-bounds READ: changed "<" to "<=" to include n
        out[idx] = flip(in[idx]);
    }
}
