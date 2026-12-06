// task: Element-wise logarithm (log(x)) (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>
extern "C" __global__ void kernel_entry(float* out, const float* in, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Removed the syncthreads() to introduce a RAW race
    out[idx] = logf(in[idx]);
}
