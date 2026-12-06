// task: Min reduction of 1D double array with `__ldg` reads
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* input, double* output, int n) {
    const long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= static_cast<long long>(n)) return;

    output[blockIdx.x] = __ldg(&input[tid]); // WAW data race introduced here
}
