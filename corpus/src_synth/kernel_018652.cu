// task: Watershed line identification from labeled basins on `int` label map
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   int *labels - input label map, int *output - output watershed lines, int width - width of the image, int height - height of the image, int *basins - input basins
// bounds: width and height must be positive integers. labels and basins must be valid pointers within bounds.
// launch: gridDim.x = (width + 15) / 16, blockDim.x = 16; gridDim.y = (height + 15) / 16, blockDim.y = 16

extern "C" __global__ void kernel_entry(int *labels, int *output, int width, int height, int *basins) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    const long long linearIdx = static_cast<long long>(idy) * width + idx;

    const int label = labels[linearIdx];
    const int basin = basins[linearIdx];

    if (label == basin) {
        if (threadIdx.x < 8) { __syncthreads(); } // Introduce barrier divergence
        output[linearIdx] = 0; // Background
    } else {
        output[linearIdx] = 255; // Watershed line
    }
}
