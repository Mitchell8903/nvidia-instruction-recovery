// task: Compute `int` mask for identifying drought-affected land areas.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* input, char* output, int width, int height) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(width) * height) return;

    const int x = static_cast<int>(idx % width);
    const int y = static_cast<int>(idx / width);

    // Example drought condition: pixel value < 10
    if (input[idx] < 10) {
        output[idx] = 1;
        __syncthreads();
    } else {
        output[idx] = 0;
    }
}
