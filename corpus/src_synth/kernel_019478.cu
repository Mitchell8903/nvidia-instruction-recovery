// task: Cost aggregation with spatially varying regularization (float, based on image edges)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   img: input image, edges: edge map, output: cost aggregation result
// bounds: img and edges must have the same dimensions [rows][cols], output has dimensions [rows-1][cols-1]
// launch: (rows+31)/32 * (cols+31)/32, 32x32

extern "C" __global__ void kernel_entry(float* img, float* edges, float* output) {
    const int rows = blockDim.y * gridDim.y + blockIdx.y;
    const int cols = blockDim.x * gridDim.x + blockIdx.x;

    if (rows >= 1 && rows < blockDim.y * gridDim.y && cols >= 1 && cols < blockDim.x * gridDim.x) {
        const int idx = (rows - 1) * (blockDim.x * gridDim.x + blockIdx.x - 1) + cols - 1;
        output[idx] = img[rows * (blockDim.x * gridDim.x + blockIdx.x - 1) + cols - 1]; // WAW race here
    }
}
