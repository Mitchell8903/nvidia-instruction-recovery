// task: Generate bootstrap confidence interval for a single coefficient (double).
// injection_type: safe

#include <cuda_runtime.h>

// args:   double* data - input data array, [0:N-1]
//        int N         - number of elements in data array
//        double* coeffs - coefficients array, [0:C-1]
//        int C           - number of coefficients
//        double* out    - output buffer for confidence interval, [0:1]
// bounds: 0 <= i < N for all accesses to data
// launch: threads per block should be a multiple of C
extern "C" __global__ void kernel_entry(double* data, int N, double* coeffs, int C, double* out) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gi = bid * blockDim.x + tid;

    if (gi >= C) return;

    double sum = 0.0;
    for (long long i = 0; i < N; ++i) {
        sum += data[i] * coeffs[gi];
    }

    __shared__ double s_sum[256];
    s_sum[tid] = sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            s_sum[tid] += s_sum[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        out[gi * 2] = s_sum[0]; // lower bound
        out[gi * 2 + 1] = s_sum[0]; // upper bound
    }
}
