// task: General: Apply element-wise `exp` function to a float array
// injection_type: war_data_race

#include <cuda_runtime.h>
extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    output[idx] = expf(input[idx]);  // Removed the barrier here
}
