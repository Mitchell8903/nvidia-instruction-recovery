// task: Generate exponential floats (lambda) using CURAND generator per thread.
// injection_type: divergent_thread

#include <cuda_runtime.h>
#include <curand_kernel.h>

// args:   lambda - pointer to output array, dimx - width of the output array, dimy - height of the output array
// bounds: dimx and dimy must be positive integers
// launch: grid-stride loop

extern "C" __global__ void kernel_entry(float* lambda, int dimx, int dimy) {
    curandState state;
    curand_init(clock64(), blockIdx.x * blockDim.x + threadIdx.x, 0, &state);

    long long idx = blockIdx.x * blockDim.x * dimy + threadIdx.x * dimy;
    for (int y = 0; y < dimy; ++y) {
        if (idx + y >= dimx * dimy) break;
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Injected barrier-divergence bug
        lambda[idx + y] = expf(curand_uniform(&state));
    }
}
