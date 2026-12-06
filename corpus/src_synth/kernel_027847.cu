// task: Clamp `double` audio samples to a specific range (min, max)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: pointer to double array of audio samples, n: number of samples, min_val: lower bound, max_val: upper bound
// bounds: n > 0, min_val <= max_val
// launch: (n+255)/256 blocks, 256 threads per block

extern "C" __global__ void kernel_entry(double* input, int n, double min_val, double max_val) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= n) { // Out-of-bounds write vulnerability
        double sample = input[idx];
        input[idx] = max(min(sample, max_val), min_val);
    }
}
