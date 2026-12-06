// task: Reduce total system potential energy (float reduction).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   system_potential_energy[] - input array of float values representing potential energy, n - number of elements in the array
// bounds: n > 0
// launch: grid-stride loop, each thread reduces a portion of the array
extern "C" __global__ void kernel_entry(float *system_potential_energy, int n) {
    extern __shared__ float shared[];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    shared[threadIdx.x] = system_potential_energy[idx];
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            shared[threadIdx.x] += shared[threadIdx.x + stride]; // OOB write here
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        system_potential_energy[blockIdx.x * blockDim.x] = shared[0];
    }
}
