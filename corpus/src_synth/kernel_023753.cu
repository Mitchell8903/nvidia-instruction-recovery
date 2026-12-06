// task: 2D Multigrid pre-smoothing step with 2 Red-Black iterations (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   inData: input data grid, outData: output data grid, width: grid width, height: grid height
// bounds: width > 0, height > 0
// launch: (width+31)/32, (height+31)/32
extern "C" __global__ void kernel_entry(float* inData, float* outData, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x - 1;
    const int y = blockIdx.y * blockDim.y + threadIdx.y - 1;

    if (x < 0 || x >= width || y < 0 || y >= height) return;

    __shared__ float s_in[3][3];
    s_in[threadIdx.y % 2][threadIdx.x % 2] = inData[y * width + x];

    __syncthreads();

    if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
        float laplacian = s_in[0][0] + s_in[0][2] + s_in[2][0] + s_in[2][2] - 4.0f * s_in[1][1];
        outData[y * width + x + 1] = s_in[1][1] - 0.25f * laplacian; // OOB write here
    }

    __syncthreads();

    if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
        float laplacian = s_in[0][0] + s_in[0][2] + s_in[2][0] + s_in[2][2] - 4.0f * s_in[1][1];
        outData[y * width + x] = s_in[1][1] - 0.25f * laplacian;
    }

    __syncthreads();
}
