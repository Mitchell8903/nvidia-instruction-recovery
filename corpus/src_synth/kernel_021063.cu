// task: Generate random integers for environment initialization (int, curand)
// injection_type: waw_data_race

#include <cuda_runtime.h>
#include <curand_kernel.h>

extern "C" __global__ void kernel_entry(int *output, int count) {
    curandState rng;
    curand_init(clock64(), blockIdx.x * blockDim.x + threadIdx.x, 0, &rng);

    for (int i = threadIdx.x; i < count; i += blockDim.x * gridDim.x) {
        // Removed atomicExch to introduce WAW race
        output[i] = curand(&rng); // Vulnerable line
    }
}
