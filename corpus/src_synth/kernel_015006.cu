// task: Compute Polyakov loops on a lattice (double)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   p_loop_output - output array for Polyakov loop values
// bounds: N is the size of the lattice in one dimension, must be even
// launch: Grid stride loop, threads per block = (N/2, 1), blocks per grid = (N/2, N/2)
extern "C" __global__ void kernel_entry(double* p_loop_output, int N) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= N) return;

    double loop_value = 1.0;
    for (int i = 0; i <= N; ++i) { // Remove bounds guard
        loop_value *= exp(i * M_PI / N);
    }
    p_loop_output[x] = loop_value;
}
