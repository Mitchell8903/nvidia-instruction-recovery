// task: Generate uniform halfs (0,1) using CURAND generator per thread.
// injection_type: waw_data_race

#include <cuda_runtime.h>
#include <curand_kernel.h>

extern "C" __global__ void kernel_entry(curandState* states, float* output, int numElements)
{
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<long long>(numElements))
        return;

    curand_init(0, index, 0, &states[index]);
    // WAW data race vulnerability: atomicAdd replaced with non-atomic write
    output[index] += curand_uniform(&states[index]); // Changed from atomicAdd to non-atomic add
}
