// task: Flow prediction head convolution (float, takes features and outputs flow)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   feat_in (input features), feat_out (output flow), width (image width), height (image height)
// bounds: width > 0, height > 0, feat_in and feat_out are 2D arrays with dimensions [height][width]
// launch: gridDim.x * blockDim.x should be at least width, gridDim.y * blockDim.y should be at least height

extern "C" __global__ void kernel_entry(float* feat_in, float* feat_out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    // Example operation: compute flow in each channel
    for (int c = 0; c < 2; ++c) { // Assuming 2 channels for simplicity
        __syncthreads(); // Remove this line to introduce the race
        feat_out[y * width * 2 + x * 2 + c] = feat_in[y * width + x] + c * 0.1f;
    }
}
