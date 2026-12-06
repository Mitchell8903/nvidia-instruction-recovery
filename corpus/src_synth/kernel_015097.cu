// task: Simulate detector dead time effects (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int* output, int width, int height) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        // Remove the if guard to allow multiple threads to write to the same address
        output[idx + idy * width] = idx + idy * width + input[idx + idy * width];
    }
}
