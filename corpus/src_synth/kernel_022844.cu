// task: Update particle positions (double) with `__fadd_rz` for specific rounding behavior.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   pos(double): Pointer to particle positions, dt(double): Time step, mask(char): Mask indicating particles to update, num(int): Number of particles
// bounds: 0 <= i < num
// launch: CUDA kernel launched with grid stride loop

__device__ double safe_add(double a, double b) {
    return __fadd_rz(a, b);
}

extern "C" __global__ void kernel_entry(double *pos, double dt, char *mask, int num) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i < num && mask[i]) {
        if (threadIdx.x % 2 == 0) { // Introduce divergence
            __syncthreads();
        }
        pos[i] = safe_add(pos[i], dt);
    }
}
