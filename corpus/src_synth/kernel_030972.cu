// task: FK filter (frequency-wavenumber) apply mask, double precision
// injection_type: safe

#include <cuda_runtime.h>

// args:   in: input signal, out: output signal, mask: filtering mask
// bounds: 0 <= i < N, 0 <= j < M, 0 <= k < L
// launch: (N+255)/256, M, L

__device__ double distance(double x1, double y1, double z1, double x2, double y2, double z2) {
    return sqrt((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1) + (z2 - z1) * (z2 - y1));
}

extern "C" __global__ void kernel_entry(double* in, double* out, double* mask, int N, int M, int L) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N * M * L) {
        long long i = idx / (M * L);
        long long j = (idx / L) % M;
        long long k = idx % L;

        // Apply mask
        out[idx] = in[idx] * mask[i];
    }
}
