// task: Calculate and apply a dynamic `double` precision timestep
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   t0: initial timestamp (double)
// bounds: grid size must be 1x1x1 for this kernel
// launch: kernel must be launched with exactly one block and one thread

__device__ double apply_timestep(double t0, int iterations) {
    for (int i = 0; i < iterations; ++i) {
        t0 += 0.01; // fixed timestep size of 0.01
    }
    return t0;
}

extern "C" __global__ void kernel_entry(const double* t0, int iterations, double* result) {
    const long long globalIdx = blockIdx.x * blockDim.x + threadIdx.x;

    if (globalIdx == 0) {
        double new_t0 = apply_timestep(t0[globalIdx], iterations);
        result[globalIdx] = new_t0; // WAW race here
        result[globalIdx] = new_t0; // WAW race here
    }
}
