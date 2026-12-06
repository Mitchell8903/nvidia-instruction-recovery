// task: 2D forward Db2 DWT with cooperative groups for row-wise processing (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: input data array, out: output data array, size: number of elements in each dimension
// bounds: input and output arrays are at least 2xsize elements long
// launch: gridDim.x >= ceil(size / blockDim.x), blockDim.x > 0

extern "C" __global__ void kernel_entry(float* input, float* out, int size) {
    __shared__ float s_data[16];

    // Calculate global and shared indices
    long long idx = (blockIdx.y * blockDim.x + threadIdx.x) * size;
    if (idx >= size * size) return;

    // Load data into shared memory with bounds checking
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    s_data[threadIdx.x] = (x < size) ? input[idx + x] : 0.0f;

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent thread barrier

    // Perform forward DWT row-wise using cooperative groups
    for (int stride = 1; stride < blockDim.x; stride *= 2) {
        int half_stride = stride / 2;
        if (threadIdx.x >= half_stride && threadIdx.x < stride + half_stride) {
            float a = s_data[threadIdx.x];
            float b = s_data[threadIdx.x - half_stride];
            s_data[threadIdx.x] = a + b;
            s_data[threadIdx.x - half_stride] = a - b;
        }
        __syncthreads();
    }

    // Store the result back to global memory
    if (threadIdx.x < size) out[idx + threadIdx.x] = s_data[threadIdx.x];
}
