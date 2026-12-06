// task: Disparity map thresholding (int16, D > threshold ? D : 0)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int16_t* input, int16_t* output, int32_t width, int32_t height, int16_t threshold) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        output[idx] = input[idx] > threshold ? input[idx] : 0;
    }
}
