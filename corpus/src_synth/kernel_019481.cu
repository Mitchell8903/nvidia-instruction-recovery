// task: Disparity map post-filtering using connected components and area thresholding (int16)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input (input disparity map), output (filtered disparity map), threshold (area threshold for connected components)
// bounds: input and output must be the same size, width and height are positive integers
// launch: kernel should be launched with a grid stride loop over the entire image

extern "C" __global__ void kernel_entry(int16_t* input, int16_t* output, int threshold) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int width = 128; // Example width
    const int height = 128; // Example height

    if (idx >= width * height) return;

    // Perform connected components and area thresholding here
    // Example:
    // int component = input[idx];
    // if (component > 0 && getComponentArea(component) < threshold) {
    //     output[idx] = -1;
    // } else {
    //     output[idx] = input[idx];
    // }

    // Introduce raw_data_race vulnerability
    __syncthreads();
}
