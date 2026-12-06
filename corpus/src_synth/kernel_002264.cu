// task: Compute 2D batched in-place float2 FFT with L1 cache hints
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data - float2* to input/output array
// bounds: data is at least size (batch_size * width * height)
// launch: gridDim.x = batch_size, blockDim.x = width, blockDim.y = height

extern "C" __global__ void kernel_entry(float2* data) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x +
                   blockIdx.y * blockDim.y * gridDim.x;
    
    if (idx < 0 || idx >= blockDim.x * blockDim.y * gridDim.x) return;

    // Example operation: in-place FFT
    float2 temp = data[idx];
    data[idx] = make_float2(temp.x * 2.0f, temp.y * 2.0f);
}
