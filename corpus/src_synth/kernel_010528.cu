// task: FDM explicit scheme, applying a smoothing filter after each time step (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in: input data, out: output data, width: grid width, height: grid height
// bounds: 0 <= x < width, 0 <= y < height
// launch: block size must be at least 3x3 to handle boundaries

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    float sum = 0.0f;

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            const int nx = x + i;
            const int ny = y + j;

            if (nx >= width || ny >= height) continue;

            sum += in[ny * width + nx];
        }
    }

    // Injected race: removed __syncthreads()
    out[idx] = sum / 9.0f;  // Race with writes
}
