// task: Multiply image by scalar `uint8` in-place
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* image, int width, int height, unsigned char scalar) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(width * height)) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        image[idx] = static_cast<char>(static_cast<unsigned char>(image[idx]) * scalar);
    }
}
