// task: Generate random normal numbers for float32
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   mean - mean of the normal distribution, std_dev - standard deviation of the normal distribution
// bounds: none
// launch: grid-stride loop
extern "C" __global__ void kernel_entry(float *output, const float mean, const float std_dev) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    output[idx] = mean + std_dev * __sinf(idx); // oob read by removing bounds guard
}
