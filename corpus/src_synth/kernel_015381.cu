// task: Solve `float` 2D Helmholtz equation using Fast Fourier Transform.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* input,        // [in] Input grid data
    float* output,       // [out] Output grid data
    int width,           // [bounds] Width of the grid
    int height,          // [bounds] Height of the grid
    float lambda         // [args] Lambda parameter for Helmholtz equation
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float shared[32][32];
    int sx = threadIdx.x;
    int sy = threadIdx.y;

    shared[sy][sx] = input[y * width + x];

    __syncthreads();

    float Laplacian = 0.0f;
    if (x > 0) Laplacian += shared[sy][sx - 1];
    if (x < width - 1) Laplacian += shared[sy][sx + 1];
    if (y > 0) Laplacian += shared[sy - 1][sx];
    if (y < height - 1) Laplacian += shared[sy + 1][sx];

    Laplacian = (Laplacian - 4.0f * shared[sy][sx]) / 4.0f;

    output[y * width + x] = input[y * width + x] - lambda * Laplacian; // OOB write here
}
