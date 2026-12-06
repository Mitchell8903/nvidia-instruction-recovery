// task: Frame differencing (absolute difference, uint8_t)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   prev_frame: input previous frame data, curr_frame: input current frame data, diff_frame: output difference frame data
// bounds: gridDim.x * blockDim.x must be at least max(width, height)
// launch: 1 block per pixel, full dimensions

extern "C" __global__ void kernel_entry(const unsigned char* prev_frame, const unsigned char* curr_frame, unsigned char* diff_frame, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < width * static_cast<long long>(height)) {
        int y = x / width;
        int idx = y * width + x;
        if (threadIdx.x % 2 == 0) { // Divergent condition
            __syncthreads(); // Barrier divergence
        }
        diff_frame[idx] = abs(static_cast<int>(prev_frame[idx]) - static_cast<int>(curr_frame[idx]));
    }
}
