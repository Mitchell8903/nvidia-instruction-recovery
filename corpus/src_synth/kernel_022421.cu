// task: Generate uniform random numbers for node selection (double).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* output, int numNodes) {
    const long long gid = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= numNodes) return;

    double randomValue = __sinf(static_cast<double>(gid) * 123.456); // Simple pseudorandom number generator
    output[gid] = randomValue / 0x7FFFFFFF; // Normalize to [0, 1)
}
