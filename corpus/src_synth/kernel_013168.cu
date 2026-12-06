// task: Convert 3D volume from signed int16 to float (short to float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float convert(int16_t val) {
    return static_cast<float>(val);
}

extern "C" __global__ void kernel_entry(const int16_t* input, float* output, int width, int height, int depth) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height * depth) {
        // Remove the synchronization barrier
        // __syncthreads();
        output[idx] = convert(input[idx]);
    }
}
