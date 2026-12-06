// task: Quantize float embedding to int8 using block-wise (group-wise) scales
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* __restrict__ input,
    int8_t* __restrict__ output,
    const float* __restrict__ scales,
    float shift,
    int numElements) {
    
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numElements) return;

    float value = input[idx];
    // Remove the synchronization barrier
    __syncthreads();
    float quantizedValue = (value - shift) / scales[blockIdx.y];
    output[idx] = static_cast<int8_t>(quantizedValue);
}
