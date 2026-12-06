// task: Generate random numbers using CURAND for measurement simulation (double, global memory)
// injection_type: raw_data_race

#include <cuda_runtime.h>
#include <curand_kernel.h>

// args:   output - pointer to global memory where random numbers will be stored
// bounds: output must point to a valid location in global memory with enough space for the requested number of random numbers
// launch: block size and grid size must be such that the total number of threads is at least equal to the number of random numbers required

extern "C" __global__ void kernel_entry(double *output, int count) {
    curandState state;
    curand_init(clock64() + threadIdx.x + blockIdx.x * blockDim.x, 0, 0, &state);

    long long idx = static_cast<long long>(blockIdx.x) * blockDim.x * gridDim.x + threadIdx.x;

    if (idx >= count) {
        return;
    }

    // Removed __syncthreads()
    output[idx] = curand_uniform_double(&state);
}
