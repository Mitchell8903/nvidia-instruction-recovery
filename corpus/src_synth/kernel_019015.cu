// task: Gaussian smoothing of Farneback polynomial coefficients (float, 5x5)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in_data - input 5x5 polynomial coefficients
// bounds: in_data is a valid 5x5 array
// launch: grid stride loop with block size (1, 1)
extern "C" __global__ void kernel_entry(float* out_data, const float* in_data) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 5 || y >= 5) return; // Bounds check

    float sum = 0.0f;
    for (int i = -2; i <= 2; ++i) {
        for (int j = -2; j <= 2; ++j) {
            int ix = x + i;
            int iy = y + j;

            if (ix >= 5 || iy >= 5) continue; // Bounds check

            sum += in_data[iy * 5 + ix];
        }
    }

    __syncthreads(); // Divergent thread vulnerability introduced here

    out_data[y * 5 + x] = sum / 25.0f;
}
