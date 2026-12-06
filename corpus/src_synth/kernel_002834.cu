// task: Update global ray counter atomically (atomic add, int ray_count, global memory).
// injection_type: safe

#include <cuda_runtime.h>

// args:   ray_count - pointer to global ray count counter
// bounds: ray_count is a valid pointer in global memory
// launch: grid-stride loop over threads

extern "C" __global__ void kernel_entry(int* ray_count) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index < 1) {
        atomicAdd(ray_count, 1);
    }
}
