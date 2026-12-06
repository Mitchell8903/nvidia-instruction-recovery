// task: Sparse tensor-vector multiply (N-dim COO, float, y=T*x, generic mode-n product)
// injection_type: safe

#include <cuda_runtime.h>

// args:   x - input vector of length N, y - output vector of length M, indices - sparse tensor indices in COO format, values - sparse tensor values, Nx - number of non-zero elements, Ny - number of outputs to compute
// bounds: Nx <= 1024 * blockDim.x * gridDim.x, Ny <= 1024 * blockDim.y * gridDim.y
// launch: (blockSizeX * gridDim.x >= N), (blockSizeY * gridDim.y >= M)

__device__ float reduce(float* values, int size) {
    __shared__ float shared[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    shared[tid] = 0.0f;
    if (i < size) {
        shared[tid] = values[i];
    }
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        __syncthreads();
        if (tid < s) {
            shared[tid] += shared[tid + s];
        }
    }
    __syncthreads();
    return shared[0];
}

extern "C" __global__ void kernel_entry(float* x, float* y, int* indices, float* values, int Nx, int Ny) {
    int myId = blockIdx.y * blockDim.y + threadIdx.y;
    if (myId >= Ny) return;

    float sum = 0.0f;
    for (int i = 0; i < Nx; ++i) {
        int index = indices[i];
        if (index == myId) {
            sum += values[i] * x[index];
        }
    }

    __syncthreads();
    y[myId] = reduce(&sum, 1);
}
