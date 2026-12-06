// task: Zero out force accumulator array (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ void zero_out(float* acc, int size) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += blockDim.x * gridDim.x) {
        acc[i] = 0.0f;
    }
}

extern "C" __global__ void kernel_entry(float* force_accumulator, int n_forces) {
    zero_out(force_accumulator, n_forces);
}
