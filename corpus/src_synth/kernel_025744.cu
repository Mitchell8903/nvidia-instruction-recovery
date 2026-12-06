// task: Generate Poisson ints (lambda) using inverse transform per thread.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *lambda, int *output, unsigned long long *seed) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    float u = __double2float_rn(1.0 / (seed[tid] * 1103515245U + 12345U));
    output[tid] = (int)(lambda[tid] * (-logf(u)));
}
