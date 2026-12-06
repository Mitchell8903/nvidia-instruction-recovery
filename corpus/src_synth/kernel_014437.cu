// task: 2D forward Bior1.5 DWT row-wise on float data (out-of-place)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in: input array of floats, out: output array of floats, width: width of the array, height: height of the array
// bounds: width and height must be powers of 2
// launch: grid size (height, width/2), block size (1, 1)
extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height) {
    __shared__ float s_in[256];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x * 2 + threadIdx.x;

    if (row < height && col < width) {
        s_in[threadIdx.x] = in[row * width + col];
        __syncthreads();

        if (threadIdx.x < width / 2) {
            float a = s_in[2 * threadIdx.x]; // OOB read
            float d = s_in[2 * threadIdx.x + 1];
            out[row * width + col] = 0.3826834954f * a + 0.9238795325f * d;
            out[row * width + (col + width / 2)] = -0.9238795325f * a + 0.3826834954f * d;
        }
    }
}
