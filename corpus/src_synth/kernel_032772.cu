// task: Generate random numbers using CURAND for measurement simulation (float, global memory)
// injection_type: waw_data_race

#include <cuda_runtime.h>
#include <curand_kernel.h>

extern "C" __global__ void kernel_entry(curandState* states, float* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    curand_init(0, idx, 0, &states[idx]);
    output[0] = curand_uniform(&states[idx]); // WAW race: multiple threads write to the same address
}
