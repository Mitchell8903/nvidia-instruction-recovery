// task: Least Squares Migration (LSM) residual calculation, single precision
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x: input data, y: output data, n: number of elements
// bounds: 0 <= i < n for all accesses to x and y
// launch: grid-stride loop with block size that divides n

__device__ float square(float x) {
    return x * x;
}

extern "C" __global__ void kernel_entry(const float* x, float* y, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i >= static_cast<long long>(n)) {
        return;
    }
    
    // Inject WAW data race by removing atomic write and serialisation guard
    y[i] = square(x[i]);  // Non-atomic write
}
