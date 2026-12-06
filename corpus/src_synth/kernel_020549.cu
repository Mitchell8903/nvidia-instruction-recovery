// task: Scale a vector by a scalar (v = alpha * v), float precision.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   alpha - scaling factor (float)
// bounds: none, grid-stride loop
// launch: grid size: 1, block size: number of elements per thread block

extern "C" __global__ void kernel_entry(float* v, float alpha, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n / 2) { // Introduce divergence by changing the condition
        v[idx] = alpha * v[idx];
        __syncthreads(); // Barrier inside the divergent branch
    }
}
