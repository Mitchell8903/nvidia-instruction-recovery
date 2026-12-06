// task: 2D inverse Haar DWT processing int16 data (row-wise)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x [input array of 2D int16 data], width [width of the input array], height [height of the input array]
// bounds: width and height are powers of 2
// launch: gridDim.x = height, blockDim.x = width
extern "C" __global__ void kernel_entry(int16_t* x, int width, int height) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= height) return;

    for (int s = 1; s < width; s *= 2) {
        __shared__ int16_t sharedX[128];
        int idx = row * width + threadIdx.x;
        
        // Load data into shared memory
        sharedX[threadIdx.x] = x[idx];
        __syncthreads();

        // Compute inverse Haar DWT
        for (int i = 0; i < s && (idx % (2 * s)) == 0; ++i) {
            int j = idx + s;
            int a = (sharedX[i] + sharedX[j]) >> 1;
            int b = (sharedX[j] - sharedX[i]) >> 1;
            x[idx] = a;  // Out-of-bounds write here: access x[idx+1]
            x[j] = b;
            __syncthreads();
        }
    }
}
