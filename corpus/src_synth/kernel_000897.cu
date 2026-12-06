// task: Dequantize int8 to float32 (y = (x-offset)*scale).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x: input int8 values, offset: int8 offset value, scale: float scale factor, y: output float values
// bounds: None
// launch: Grid-stride loop for all elements

__device__ __forceinline__ float dequantize(int8_t x, int8_t offset, float scale) {
    return (x - static_cast<float>(offset)) * scale;
}

extern "C" __global__ void kernel_entry(const int8_t* x, const int8_t* offset, const float* scale, float* y, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        // Remove the syncthreads() after the write to introduce a RAW race
        __syncthreads();
        y[idx] = dequantize(x[idx], offset[0], scale[0]);
    }
}
