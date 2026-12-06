// task: Generate uniform random numbers (double) for a batch of threads.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* output, int batchSize) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    //if (idx >= batchSize) return;  // Removed bounds check

    // Simple uniform random number generator using a linear congruential method
    unsigned seed = idx * 123456789 + 987654321;
    double randomValue = static_cast<double>(seed) / UINT_MAX;
    
    output[idx + 1] = randomValue;  // Shifted write index by +1
}
