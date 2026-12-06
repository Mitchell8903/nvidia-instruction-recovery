// task: Fill a tensor with a constant value (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, float value, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Introduce a write-after-read data race by removing the syncthreads
    output[idx] = value;  // This line should be before the barrier for a WAR race

    __syncthreads();
}
