// task: JFA propagation where jump distances are scaled by a global factor (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src_data: pointer to input data array
//         dst_data: pointer to output data array
//         scale_factor: scaling factor for jump distances
//         width: width of the data grid
//         height: height of the data grid
// bounds: width, height > 0
// launch: grid stride loop, block size 1x1x1

extern "C" __global__ void kernel_entry(float* src_data, float* dst_data, float scale_factor, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    int idx = y * width + x;
    dst_data[idx] = src_data[idx] * scale_factor; // Out-of-bounds write here
}
