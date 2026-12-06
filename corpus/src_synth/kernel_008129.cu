// task: Perform 3x3 Median filter on 16-bit unsigned integer (ushort) image
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(ushort* input, ushort* output, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    __shared__ ushort shared[9];
    int indices[] = { -1, 0, 1, -width, 0, width, -width-1, -width+1, width-1 };

    for (int i = 0; i < 9; ++i) {
        int x = idx + indices[i] % width;
        int y = idy + indices[i] / width;

        if (x >= 0 && x < width && y >= 0 && y < height) {
            shared[i] = input[y * width + x];
        } else {
            shared[i] = 0; // Boundary condition
        }
    }

    __syncthreads();

    unsigned short values[9];
    for (int i = 0; i < 9; ++i) {
        values[i] = shared[i]; // Removed atomicity
    }

    // Sort the values to find the median
    for (int i = 1; i < 9; ++i) {
        for (int j = 0; j < 9 - i; ++j) {
            if (values[j] > values[j + 1]) {
                unsigned short temp = values[j];
                values[j] = values[j + 1];
                values[j + 1] = temp;
            }
        }
    }

    output[idy * width + idx] = values[4]; // Median value
}
