// task: Generate random numbers for local search (epsilon) using curand_normal (float)
// injection_type: oob_read

#include <cuda_runtime.h>
#include <curand_kernel.h>

// args:   float *out - output array to store random numbers
// bounds: out is allocated and large enough for the grid size, block size is 1D
// launch: gridDim.x * blockDim.x must be equal to or greater than the size of out

extern "C" __global__ void kernel_entry(float *out) {
    curandState state;
    curand_init(clock64() + threadIdx.x, 0, 0, &state);

    long long idx = static_cast<long long>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx <= gridDim.x * blockDim.x) {  // Change to out-of-bounds read
        out[idx] = curand_normal(&state);
    }
}
