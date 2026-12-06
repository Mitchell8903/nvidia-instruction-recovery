// task: Trapezoidal Rule for double user-defined function (UDF) (f(x)) with per-block partial sums to global memory with loop unrolling
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ double trapezoidalRule(double a, double b, int N, const double* udf) {
    if (N <= 0) return 0.0;
    double h = (b - a) / N;
    double sum = 0.5 * (udf[0] + udf[N]);
    for (int i = 1; i < N; ++i) {
        sum += udf[i];
    }
    return sum * h;
}

extern "C" __global__ void kernel_entry(double* udf, int n, double* partialSums) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int totalThreads = blockDim.x * gridDim.x;
    const long long index = (long long)bid * totalThreads + tid;

    if (index >= n) return;

    __shared__ double udfShared[16];
    udfShared[tid] = udf[index];
    __syncthreads();

    int unrollCount = 16 / blockDim.x;
    for (int i = 0; i < unrollCount; ++i) {
        if (tid + i * blockDim.x < n) {
            partialSums[bid] += trapezoidalRule(udf[index], udf[index + i * blockDim.x + 1], blockDim.x, udfShared); // OOB READ
        }
    }
}
