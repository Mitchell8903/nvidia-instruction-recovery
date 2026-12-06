// task: Sound Pressure Level (SPL) mapping on a 2D grid (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data_in - input sound pressure data in float, size = width * height
//         width   - width of the input and output grids, positive integer
//         height  - height of the input and output grids, positive integer
// bounds: width > 0, height > 0
// launch: grid stride loop over (x, y) with block size (16, 16)
extern "C" __global__ void kernel_entry(float* data_in, int width, int height, float* data_out) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= static_cast<long long>(width) || y >= static_cast<long long>(height)) return;

    // Calculate SPL using a simple formula for demonstration
    const float pressure = data_in[y * width + x];
    const float spl = 20.0f * log10f(pressure / 20e-6f); // Assuming reference pressure of 20 micro Pa

    __shared__ float shared_spl;
    if (threadIdx.x < blockDim.x - 1) {
        shared_spl = spl;
    }

    __syncthreads();

    data_out[y * width + x] = shared_spl;
}
