// task: 2D SWT level 2 decomposition (Haar, float, in-place)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_data - [input array of floats]
// bounds: width and height must be powers of 2
// launch: gridDim.x = blockDim.x = width/2; gridDim.y = blockDim.y = height/2

extern "C" __global__ void kernel_entry(float* input_data, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width / 2 && y < height / 2) {
        int index = y * width + x;
        float a = input_data[index];
        float b = input_data[index + width];

        if (threadIdx.x < blockDim.x / 2) { // Introduce barrier divergence
            __syncthreads();
        }

        input_data[index] = (a + b) * 0.5f; // average
        input_data[index + width] = (b - a) * 0.5f; // difference
    }
}
