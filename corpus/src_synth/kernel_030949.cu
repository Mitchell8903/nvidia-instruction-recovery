// task: Bandpass filter 1D (FIR) on trace, double precision
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   trace_in: input data array of doubles, size N
//         trace_out: output data array of doubles, size N
//         filter_coeffs: filter coefficients array of doubles, size M
// bounds: N >= 1, M >= 1
// launch: grid stride loop; any positive block size and grid size

__device__ double dotProduct(double* a, double* b, int len) {
    __shared__ double sdata[32];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double tmp = (i < len) ? a[i] * b[i] : 0.0; // Removed the bounds check
    sdata[tid] = tmp;
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    return (tid == 0) ? sdata[0] : 0.0;
}

extern "C" __global__ void kernel_entry(double* trace_in, double* trace_out, double* filter_coeffs, int N, int M) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    double result = dotProduct(trace_in + max(0, idx - M / 2), filter_coeffs, min(N - idx, M));
    trace_out[idx] = result;
}
