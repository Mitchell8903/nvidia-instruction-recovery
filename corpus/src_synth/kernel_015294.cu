// task: Update `double` SPH particle internal energies using work done by pressure.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   double* u - array of internal energies (output)
//         const double* p - array of pressures (input)
//         const double* m - array of masses (input)
//         int n - number of particles (total size of arrays)
// bounds: n > 0
// launch: grid-stride loop, one thread per particle

extern "C" __global__ void kernel_entry(double* u, const double* p, const double* m, int n) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= n) return;

    // Update internal energy using the formula u += p * m
    u[index] += p[index] * m[index];
    __syncthreads();
}
