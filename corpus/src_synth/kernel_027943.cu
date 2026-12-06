// task: Apply a triangular window to `double` audio samples
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input array of audio samples, output: output array with triangular window applied
// bounds: input and output arrays must have the same size (N), N > 0
// launch: grid stride loop over input array

__device__ double triangular_window(long long idx, long long N) {
    if (idx < 0 || idx >= N) return 0.0;
    double x = (double)idx / (N - 1);
    return 1.0 - fabs(2.0 * x - 1.0);
}

extern "C" __global__ void kernel_entry(double* input, double* output, long long N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        double window = triangular_window(idx, N);
        output[idx] = input[idx] * window;
    }
}
