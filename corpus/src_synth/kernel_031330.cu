// task: Update wellbore pressure for producer using Peaceman formula (double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   w: double* - output array of updated pressures
// bounds: WLEN: int - length of the output array
// launch: 1D grid, block size determines number of producers processed per block

__device__ double calculatePeaceman(double pressure, double k, double r, double r0) {
    return pressure / (k * r * (log(r / r0) + 1.0));
}

extern "C" __global__ void kernel_entry(double* w, int WLEN, double k, double r, double r0) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < WLEN && threadIdx.x % 2 == 0) { // Introduce barrier divergence
        __syncthreads();
    }
    
    if (idx < WLEN) {
        w[idx] = calculatePeaceman(w[idx], k, r, r0);
    }
}
