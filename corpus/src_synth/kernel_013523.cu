// task: 2D FBP Shepp-Logan filter application, double, global memory
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input (double*): input image data, output (double*): output image data, size (int[2]): image dimensions
// bounds: input and output images are of equal size
// launch: 1D grid with block size = 32

extern "C" __global__ void kernel_entry(double* input, double* output, int size[2]) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= size[0] || y >= size[1]) return;

    double sum = 0.0;
    for (int i = -8; i <= 8; ++i) {
        for (int j = -8; j <= 8; ++j) {
            int idx_in = (y + i) * size[0] + (x + j);
            if (idx_in >= 0 && idx_in < size[0] * size[1]) {
                sum += input[idx_in];
            }
        }
    }

    output[y * size[0] + x] = sum;
}
