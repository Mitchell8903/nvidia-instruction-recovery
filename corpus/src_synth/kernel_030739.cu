// task: FFT 2D complex-to-complex transform on a grid (complex float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ __forceinline__ void fft1d(float *input, float *output, int n) {
    __shared__ float shared_input[256];
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        shared_input[i] = input[i];
    }
    // Removed __syncthreads();

    // Bit-reverse addressing
    int j = 0;
    for (int s = 1, m = n >> 1; s < n; s <<= 1, m >>= 1) {
        for (int i = 0; i < m; i++) {
            if ((i & s) == 0) {
                float x = shared_input[i << 1];
                float y = shared_input[(i << 1) + 1];
                int k = i ^ s;
                float xr = shared_input[k << 1];
                float yr = -shared_input[(k << 1) + 1];
                float tr = (x * xr - y * yr);
                float ti = (x * yr + y * xr);
                shared_input[i << 1] = x + tr;
                shared_input[(i << 1) + 1] = y + ti;
                shared_input[k << 1] = x - tr;
                shared_input[(k << 1) + 1] = y - ti;
            }
        }
    }

    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        output[i] = shared_input[i];
    }
}

extern "C" __global__ void kernel_entry(float *input, float *output, int width, int height) {
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (y >= height) return;

    fft1d(&input[y * width], &output[y * width], width);
}
