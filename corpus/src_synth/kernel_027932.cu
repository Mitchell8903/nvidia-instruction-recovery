// task: MFCC - calculate log energies and DCT (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in: input array of floats, out: output array of floats
// bounds: in and out arrays must be of size n
// launch: grid stride loop with block size 256

__device__ float log_energy(float* in, int i) {
    return logf(in[i]);
}

__device__ float dct(float* in, int N, int k) {
    float sum = 0.0f;
    for (int n = 0; n < N; ++n) {
        sum += in[n] * cosf((2 * n + 1) * k * M_PI / (2 * N));
    }
    return sqrt(2.0f / N) * sum;
}

extern "C" __global__ void kernel_entry(float* in, float* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        // Injected WAW data race: multiple threads write to the same memory address without coordination
        out[0] = dct(in, n, i);
    }
}
