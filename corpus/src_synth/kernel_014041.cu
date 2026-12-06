// task: Float 1D Exponential decay (y[i]=exp(-alpha*i))
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   y: output array, alpha: decay factor, n: size of array
// bounds: y must have at least n elements, alpha is a float
// launch: grid-stride loop, no shared memory

extern "C" __global__ void kernel_entry(float *y, float alpha, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i <= static_cast<long long>(n)) { // Injection point
        y[i] = expf(-alpha * i);
    }
}
