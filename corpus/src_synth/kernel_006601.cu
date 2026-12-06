// task: Calculate total particle mass (double, warp-level sum).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   particles - input array of particle masses (double)
// bounds: particles is a valid pointer to at least gridDim.x * blockDim.x doubles
// launch: gridDim.x * blockDim.x should be a multiple of warp size

extern "C" __global__ void kernel_entry(double* particles, double* total_mass) {
    extern __shared__ double s_sum[];

    long long tid = threadIdx.x + blockIdx.x * blockDim.x;
    s_sum[threadIdx.x] = 0.0;

    if (tid < blockDim.x * gridDim.x) {
        s_sum[threadIdx.x] = particles[tid]; // Original line
        //s_sum[threadIdx.x] = particles[tid + 1]; // Injected out-of-bounds read
    }

    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        __syncthreads();
        if (threadIdx.x < offset) {
            s_sum[threadIdx.x] += s_sum[threadIdx.x + offset];
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        atomicAdd(total_mass, s_sum[0]);
    }
}
