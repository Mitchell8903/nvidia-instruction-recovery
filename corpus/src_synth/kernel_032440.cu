// task: DNA strand melting curve simulation (double, per-base)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   T[] - input temperature array, L[] - output length array, N - number of base pairs
// bounds: 0 <= i < N; T[i] in [250.0, 450.0]; L[i] is undefined
// launch: gridDim.x * blockDim.x >= N

__device__ double calculateLength(double temperature) {
    // Simplified melting curve formula for demonstration purposes
    return 100.0 - (temperature - 373.15) / 2;
}

extern "C" __global__ void kernel_entry(const double* T, double* L, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N && threadIdx.x % 2 == 0) { // Divergent condition
        __syncthreads(); // Barriers diverge here
    }
    if (i < N) {
        L[i] = calculateLength(T[i]);
    }
}
