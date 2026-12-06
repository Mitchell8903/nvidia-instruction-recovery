// task: Generate random numbers in parallel for MC steps (float, CURAND).
// injection_type: oob_write

#include <cuda_runtime.h>
#include <curand_kernel.h>

extern "C" __global__ void kernel_entry(curandState* states, float* output, int num_elements) {
    unsigned int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_elements) return;

    curand_init(0, tid, 0, &states[tid]);
    output[tid] = curand_uniform(&states[tid]); // Out-of-bounds write here: output[tid + 1]
}
