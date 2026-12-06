// task: SAD cost for half images (9x9 window, shared memory, fused sum)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* input1, char* input2, char* output, int width, int height) {
    const int window_size = 9;
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ char shared1[window_size * window_size];
    __shared__ char shared2[window_size * window_size];

    int idx1 = (y * width + x) * 3; // Assuming input images are in BGR format
    int idx2 = ((y + height / 2) * width + x) * 3;

    long long sum = 0;
    for (int dy = 0; dy < window_size; ++dy) {
        for (int dx = 0; dx < window_size; ++dx) {
            int gx = x - window_size / 2 + dx;
            int gy = y - window_size / 2 + dy;

            if (gx >= width || gy >= height) continue;

            int idx1_offset = ((gy * width + gx) * 3);
            int idx2_offset = ((gy + height / 2) * width + gx) * 3;

            shared1[idx1_offset] = input1[idx1_offset];
            shared2[idx2_offset] = input2[idx2_offset];

            __syncthreads();

            sum += abs(shared1[idx1_offset] - shared2[idx2_offset]);
        }
    }

    output[(y * width + x) * 3 + 1] = (char)(sum >> 8); // Out-of-bounds write
}
