// task: CEM 2D stencil average (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define STENCIL_SIZE 3

// args:   data: input/output array of floats
// bounds: data is at least (gridDim.x + 2) * (gridDim.y + 2) elements large
// launch: gridDim.x * blockDim.x must be equal to the number of rows in data minus 2
//         gridDim.y * blockDim.y must be equal to the number of columns in data minus 2

__device__ float stencil_average(float* data, int x, int y) {
    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            sum += data[(y + i) * blockDim.x * gridDim.x + x + j];
        }
    }
    return sum / STENCIL_SIZE;
}

extern "C" __global__ void kernel_entry(float* data) {
    int x = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int y = blockIdx.y * blockDim.y + threadIdx.y + 1;

    if (x >= gridDim.x && y >= gridDim.y) {
        return;
    }

    __shared__ float shared_data[STENCIL_SIZE][STENCIL_SIZE];
    int shared_x = threadIdx.x % STENCIL_SIZE;
    int shared_y = threadIdx.y % STENCIL_SIZE;

    // Load stencil into shared memory
    if (x + threadIdx.x < gridDim.x + 2 && y + threadIdx.y < gridDim.y + 2) {
        shared_data[shared_y][shared_x] = data[(y + threadIdx.y) * blockDim.x * gridDim.x + x + threadIdx.x];
    }

    // Calculate stencil average
    float avg = stencil_average(&shared_data[0][0], shared_x, shared_y);

    // Write result back to global memory
    if (x < gridDim.x && y < gridDim.y) {
        data[y * blockDim.x * gridDim.x + x] = avg;
    }
}
