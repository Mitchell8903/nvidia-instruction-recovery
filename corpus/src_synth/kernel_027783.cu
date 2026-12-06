// task: Transform Coefficient Level Mapping (int16 to int8, for reduced bit depth)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const short* input, 
    char* output, 
    int width, 
    int height) {

    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        long long idx = y * static_cast<long long>(width) + x;
        if (threadIdx.x < 16) { __syncthreads(); } // Injected barrier divergence
        output[idx] = static_cast<char>(input[idx]);
    }
}
