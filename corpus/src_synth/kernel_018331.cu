// task: Transposed convolution (deconv), 2x2 kernel, stride 2, float
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: input image data (W*H)
// bounds: W and H are multiples of 2
// launch: grid=(W/2, H/2), block=(1, 1, 1)
extern "C" __global__ void kernel_entry(float* output, const float* input, int W, int H) {
    const int x = blockIdx.x * 2;
    const int y = blockIdx.y * 2;

    if (x >= W || y >= H) return;

    // Initialize shared memory
    __shared__ float tile[2][2];

    // Load data into shared memory
    tile[0][0] = input[y * W + x];
    tile[1][0] = input[(y + 1) * W + x];
    tile[0][1] = input[y * W + (x + 1)];
    tile[1][1] = input[(y + 1) * W + (x + 1)];

    // Compute output for current pixel
    output[y * (W / 2) + x] = 
        tile[0][0] + tile[1][0] +
        tile[0][1] + tile[1][1];
}
