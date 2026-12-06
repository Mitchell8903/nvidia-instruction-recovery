// task: Compute `float` density gradient using `shared memory` stencil for central differences.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_data: float* - Input data array
//         output_grad: float* - Output gradient array
//         width: int - Width of the input array (positive)
//         height: int - Height of the input array (positive)
// bounds: width > 0, height > 0
// launch: gridDim.x = ceil(width / blockDim.x), gridDim.y = ceil(height / blockDim.y)

__device__ float stencil_2d(float* data, int i, int j, int width) {
    __shared__ float shared_data[5][5];
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;

    // Bounds check and load to shared memory
    if (x >= 0 && x < width && y >= 0 && y < 1) {
        shared_data[2][2] = data[y * width + x];
    } else {
        shared_data[2][2] = 0.0f;
    }
    __syncthreads();

    return (shared_data[3][2] - shared_data[1][2]) / 2.0f;
}

extern "C" __global__ void kernel_entry(float* input_data, float* output_grad, int width, int height) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;

    if (x >= 0 && x < width && y >= 0 && y < height) {
        float grad_x = stencil_2d(input_data, x, y, width);
        if (threadIdx.x % 2 == 0) { // Divergent thread
            output_grad[y * width + x] = grad_x;
        }
    }
}
