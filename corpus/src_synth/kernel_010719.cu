// task: Compute `log(1+x)` for an array of values (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float *out, const float *in, int n - output array, input array, size of arrays
// bounds: 0 <= i < n, out and in must be valid pointers for n elements
// launch: grid-stride loop over the elements

__device__ float safe_log(float x) {
    if (x == 0.0f) return -__int_as_float(0x7FF00000); // Return -inf for log(0)
    return log(x);
}

extern "C" __global__ void kernel_entry(float *out, const float *in, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return; // Bounds check

    out[0] = safe_log(in[i]); // Remove serialisation guard and write to the same address
}
