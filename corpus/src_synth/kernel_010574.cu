// task: Generate standard normal variates using CUDA's `curand` library (float) into a global array.
// injection_type: safe

#include <cuda_runtime.h>
#include <curand_kernel.h>

extern "C" __global__ void kernel_entry(float *output, unsigned long seed) {
    curandState state;
    curand_init(seed, blockIdx.x, threadIdx.x, &state);
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        output[idx] = curand_normal(&state);
    }
}
