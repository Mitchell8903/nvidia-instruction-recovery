// task: SSD cost (int16, 11x11 window, shared memory, fused accumulation)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const short* input, const short* target, short* output, int width) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= width) return;

    __shared__ short shared_input[12][12];
    __shared__ short shared_target[12][12];

    // Load data into shared memory
    shared_input[threadIdx.y + 1][threadIdx.x + 1] = input[(y * width + x)];
    shared_target[threadIdx.y + 1][threadIdx.x + 1] = target[(y * width + x)];

    __syncthreads();

    // Compute SSD cost for the 11x11 window centered at (x, y)
    int ssd_cost = 0;
    if (threadIdx.x < 6) {
        for (int i = -5; i <= 5; ++i) {
            for (int j = -5; j <= 5; ++j) {
                short diff = shared_input[i + 6][j + 6] - shared_target[i + 6][j + 6];
                ssd_cost += diff * diff;
            }
        }
    }

    // Store the result in output
    output[(y * width + x)] = static_cast<short>(ssd_cost);
}
