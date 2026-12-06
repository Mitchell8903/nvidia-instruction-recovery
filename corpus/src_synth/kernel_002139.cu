// task: Compute 2D batched in-place float2 FFT using shared memory tiles
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in - input 2D batched float2 array, out - output 2D batched float2 array, N - size of each dimension, batchSize - number of batches
// bounds: N is power of 2, batchSize is a positive integer
// launch: gridDim.x = (N + blockDim.x - 1) / blockDim.x, gridDim.y = (N + blockDim.y - 1) / blockDim.y, blockDim.x = warp size, blockDim.y = any value that fits within shared memory constraints
extern "C" __global__ void kernel_entry(float2* in, float2* out, int N, int batchSize) {
    __shared__ float2 s_data[32][32];

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x <= N && y <= N) {  // Out-of-bounds read due to off-by-one error
        s_data[threadIdx.y][threadIdx.x] = in[y * N + x];
    }

    __syncthreads();

    // Perform FFT computations using shared memory tiles
    // This is a simplified example, actual implementation would require additional logic for FFT computation
    if (x < N && y < N) {
        out[y * N + x].x = s_data[threadIdx.y][threadIdx.x].x;
        out[y * N + x].y = s_data[threadIdx.y][threadIdx.x].y;
    }
}
