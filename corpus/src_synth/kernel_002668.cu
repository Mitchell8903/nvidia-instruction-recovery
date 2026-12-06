// task: Clear accumulation buffer for next frame (float4 color, float weight, global memory write).
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float4* accum_buffer, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x + (long long)blockIdx.y * blockDim.y * gridDim.x * blockDim.x;
    
    if (idx >= static_cast<long long>(width * height)) {
        return;
    }
    
    accum_buffer[idx] = make_float4(threadIdx.x, threadIdx.y, blockIdx.x, blockIdx.y);
}
