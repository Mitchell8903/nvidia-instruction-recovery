// task: Matrix reduce by maximum absolute value (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *matrix, float *result, int width, int height) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= height || col >= width) {
        return;
    }

    __shared__ float shared_max[16];
    int tid = threadIdx.x % 16;
    shared_max[tid] = matrix[row * width + col]; // OOB read here: tid could be equal to 15, accessing shared_max[16]
    __syncthreads();

    for (int s = 8; s > 0; s >>= 1) {
        if (tid < s) {
            shared_max[tid] = fmaxf(shared_max[tid], shared_max[tid + s]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        result[blockIdx.y * blockDim.y / 16] = shared_max[0];
    }
}
