// task: Compute 1D in-place double2 FFT of size 32 using register-tiling
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input - input array of double2, output - output array of double2
// bounds: input/output arrays are of size 32
// launch: 1D grid and block of size 32

__device__ __forceinline__ void butterfly(double2 a, double2 b, double2 &c, double2 &d) {
    c.x = a.x + b.x;
    c.y = a.y + b.y;
    d.x = a.x - b.x;
    d.y = a.y - b.y;
}

extern "C" __global__ void kernel_entry(double2 *input, double2 *output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= 32) return;

    // Butterfly operations
    for (int s = 1; s < 32; s *= 2) {
        __shared__ double2 shared_mem[32];
        int j = idx ^ s;
        shared_mem[threadIdx.x] = input[j];
        __syncthreads();

        if (idx < j) {
            double2 a = input[idx];
            double2 b = shared_mem[threadIdx.x]; // Out-of-bounds read here
            butterfly(a, b, output[idx], output[j]);
        }
    }
}
