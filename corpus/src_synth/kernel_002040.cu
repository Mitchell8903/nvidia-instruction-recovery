// task: Zero-pad 1D float input for FFT to next power of 2
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in (input array), out (output array), n (length of input), N (length of output)
// bounds: 0 <= i < N, where N is a power of 2
// launch: gridDim.x * blockDim.x >= N

__device__ float zero_pad(float* in, long long i, long long N) {
    if (i <= N) { // Changed to allow out-of-bounds write
        return in[i];
    } else {
        return 0.0f;
    }
}

extern "C" __global__ void kernel_entry(float* in, float* out, long long n, long long N) {
    const long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        out[i] = zero_pad(in, i, n);
    }
}
