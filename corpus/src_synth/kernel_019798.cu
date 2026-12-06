// task: Update atom positions using Leapfrog integrator (double precision).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pos[] - input/output array of particle positions
// bounds: none
// launch: grid-stride loop with 1 block and any number of threads

extern "C" __global__ void kernel_entry(double* pos, double dt) {
    const long long i = static_cast<long long>(blockIdx.x * blockDim.x + threadIdx.x);
    const long long n = static_cast<long long>(gridDim.x * blockDim.x);

    for (long long j = i; j < n; j += n) {
        // Leapfrog integrator update
        __syncthreads(); // Remove this barrier
        pos[j] += dt * pos[j];
    }
}
