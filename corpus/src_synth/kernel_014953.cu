// task: Generate random numbers using CURAND library (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>
#include <curand_kernel.h>

extern "C" __global__ void kernel_entry(curandState *state, float *output) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    output[index] = curand_uniform(state);  // Race here
}
