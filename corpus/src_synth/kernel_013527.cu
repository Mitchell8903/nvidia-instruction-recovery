// task: 2D FBP Kaiser window filter application, double, global memory, frequency domain
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   src_data - pointer to input image data in global memory
//         dst_data - pointer to output image data in global memory
//         window - pointer to Kaiser window coefficients in global memory
// bounds: src_data and dst_data have dimensions [height][width]
//         window has dimension [width]
// launch: gridDim.x = (width + 1023) / 1024, blockDim.x = 1024
extern "C" __global__ void kernel_entry(double* src_data, double* dst_data, double* window, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width) return;

    double sum = 0.0;
    for (int y = 0; y < height; ++y) {
        if (threadIdx.x % 2 == 0) { // Divergent condition
            __syncthreads(); // Barrier inside the divergent branch
        }
        sum += src_data[y * width + x] * window[x];
    }
    dst_data[x] = sum;
}
