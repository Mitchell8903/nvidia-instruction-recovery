// task: Global Max pooling, NCHW, float32 (reduce HxW to 1x1).
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input tensor of shape [N, C, H, W], output: output tensor of shape [N, C]
// bounds: N > 0, C > 0, H > 0, W > 0
// launch: threads per block = 256, blocks per grid calculated as ((C + 255) / 256) * ((N * H * W + 255) / 256)
extern "C" __global__ void kernel_entry(float* input, float* output, int N, int C, int H, int W) {
    __shared__ float shared[256];
    int tid = threadIdx.x;
    int idx = blockIdx.y * blockDim.x + threadIdx.x;

    // Initialize shared memory
    if (idx < 256) {
        shared[tid] = -1.0e38f; // Initialize to a very small value
    }
    __syncthreads();

    // Load data into shared memory
    int n = blockIdx.z;
    int c = blockIdx.y * blockDim.x + threadIdx.x;
    if (c < C && idx < H * W) {
        float val = input[n * C * H * W + c * H * W + idx];
        if (val > shared[tid]) {
            shared[tid] = val;
        }
    }
    __syncthreads();

    // Reduce within block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && tid + s < 256) {
            if (shared[tid] < shared[tid + s]) {
                shared[tid] = shared[tid + s];
            }
        }
        __syncthreads();
    }

    // Write result to global memory
    if (tid == 0) {
        output[n * C + c] = shared[0];
    }
}
