// task: Compute 1D out-of-place double2 FFT for mixed-precision emulation on double-precision hardware
// injection_type: oob_read

// args:   in: input array of double2, out: output array of double2, N: size of the array
// bounds: N must be a power of 2
// launch: gridDim.x * blockDim.x >= N / 2

#include <cuda_runtime.h>

__device__ inline void butterfly(double2& a, double2& b) {
    double2 t = a;
    a.x = a.x + b.x;
    a.y = a.y + b.y;
    b.x = t.x - b.x;
    b.y = t.y - b.y;
}

extern "C" __global__ void kernel_entry(double2* in, double2* out, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N / 2) return;

    long long step = 1;
    while (step < N) {
        __syncthreads();
        int j = idx ^ step;
        butterfly(in[j], in[idx]); // oob read here
        step *= 2;
    }
    __syncthreads();

    for (int k = blockDim.x; k > 0; k >>= 1) {
        if ((idx & (k - 1)) == 0 && idx + k < N / 2) {
            double2 temp = in[idx + k];
            in[idx + k] = in[idx];
            in[idx] = temp;
        }
    }

    for (int i = 0; i < N; i += blockDim.x) {
        int j = idx ^ i;
        if (j > idx) {
            butterfly(out[j], out[idx]);
        }
    }
}
