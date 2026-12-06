// task: Batched vector ReLU in-place for half
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float relu(float x) {
    return max(x, 0.0f);
}

extern "C" __global__ void kernel_entry(char* input_output, long long n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Move the sync before the write
    __syncthreads();

    input_output[idx] = relu(static_cast<float>(input_output[idx]));
}
