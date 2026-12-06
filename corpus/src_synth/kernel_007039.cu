// task: Generate random numbers for stochastic dynamics using `curand_normal` (float)
// injection_type: oob_write

#include <cuda_runtime.h>
#include <curand_kernel.h>

__device__ float generate_random(curandState *state) {
    return curand_normal(state);
}

extern "C" __global__ void kernel_entry(float *output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= num_elements) {  // Change this to introduce OOB WRITE

        curandState state;
        curand_init(clock64() + idx, idx, 0, &state);

        output[idx] = generate_random(&state);
    }
}
