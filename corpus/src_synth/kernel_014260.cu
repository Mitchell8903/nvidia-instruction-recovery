// task: 2D forward Haar DWT for LH subband computation (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in: input data array, out: output data array, width: width of the input image, height: height of the input image
// bounds: width and height must be powers of 2
// launch: gridDim.x = height / 2, blockDim.x = width, sharedMemSize = sizeof(float) * (width + 16)
extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height) {
    extern __shared__ float shared[];

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * 2 + threadIdx.y;

    // Bounds check
    if (x >= width || y >= height) return;

    // Load data into shared memory
    shared[threadIdx.x] = in[y * width + x];
    // Removed __syncthreads();

    // Compute LH subband
    int stride = blockDim.x;
    while (stride > 1) {
        __shared__ float temp[256];
        if (threadIdx.x < stride / 2) {
            temp[threadIdx.x] = shared[threadIdx.x * 2] - shared[threadIdx.x * 2 + 1];
            temp[threadIdx.x + stride / 2] = shared[threadIdx.x * 2] + shared[threadIdx.x * 2 + 1];
        }
        // __syncthreads(); removed
        if (threadIdx.x < stride / 4) {
            float a = temp[threadIdx.x * 4] - temp[threadIdx.x * 4 + 3];
            float b = temp[threadIdx.x * 4] + temp[threadIdx.x * 4 + 3];
            float c = temp[threadIdx.x * 4 + 1] - temp[threadIdx.x * 4 + 2];
            float d = temp[threadIdx.x * 4 + 1] + temp[threadIdx.x * 4 + 2];
            shared[threadIdx.x] = a + b;
            shared[stride / 2 + threadIdx.x] = c + d;
        }
        // __syncthreads(); removed
        stride /= 2;
    }

    // Store result
    out[y * width + x] = shared[0];
}
