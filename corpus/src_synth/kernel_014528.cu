// task: 2D forward Haar DWT on a toroidal grid (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   data: input/output array of floats, size: number of elements, block_size: size of the block for processing
// bounds: size is multiple of 2^k where k >= 0, block_size <= size/2, block_size even
// launch: grid size = (size + block_size - 1) / block_size, block size = block_size
extern "C" __global__ void kernel_entry(float* data, int size, int block_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Ensure index is within bounds for the toroidal grid
    int i = idx % size;
    int j = i / size;

    __shared__ float shared[256];
    shared[threadIdx.x] = data[idx];
    __syncthreads();

    int half_size = size / 2;
    int stride = block_size * half_size;
    for (int s = block_size; s >= 1; s >>= 1) {
        if (threadIdx.x < s) {
            int a_idx = idx - s * (idx & (s - 1));
            int b_idx = a_idx + s / 2;
            float a = shared[a_idx];
            float b = shared[b_idx];
            float sum = a + b;
            float diff = a - b;
            shared[a_idx] = sum;
            shared[b_idx] = diff;
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        data[idx] = shared[0];
    }
}
