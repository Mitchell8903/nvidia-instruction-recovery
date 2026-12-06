// task: Float 1D Phase Unwrap (unwrap angles after FFT)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in[0]: input angles [float*], out[0]: unwrapped angles [float*], N: number of elements [int]
// bounds: N > 0, in and out are valid pointers for at least N elements
// launch: grid size (N + block size - 1) / block size, 1 block

__device__ float unwrap(float prev, float current) {
    float diff = current - prev;
    if (diff < -M_PI) {
        return prev + 2 * M_PI;
    } else if (diff > M_PI) {
        return prev - 2 * M_PI;
    }
    return current;
}

extern "C" __global__ void kernel_entry(float* in, float* out, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Remove the bounds check
    // if (idx >= N) return;

    if (idx == 0) {
        out[idx] = in[idx];
    } else {
        out[idx] = unwrap(out[idx - 1], in[idx]);
    }
}
