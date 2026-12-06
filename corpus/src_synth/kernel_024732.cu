// task: Compute `int8` quantized L2 regularization penalty.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data: input data of size (gridDim.x * blockDim.x), type char, 
// bounds: gridDim.x * blockDim.x <= 1024
// launch: block size must be a power of two
extern "C" __global__ void kernel_entry(char* data, float lambda) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float squared_sum = 0.0f;
    for (int i = 0; i < 8; ++i) {
        int8_t value = data[idx * 8 + i];
        squared_sum += static_cast<float>(value * value);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float regularization = lambda * squared_sum;
        atomicAdd(reinterpret_cast<float*>(&data[idx * 8]), regularization); // OOB write
    }
}
