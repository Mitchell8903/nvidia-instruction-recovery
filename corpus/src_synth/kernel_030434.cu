// task: PIC particle emission from boundary (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   emit_rate: float, number of particles to emit per cell
// bounds: grid size is at least 1x1, block size is at least 1x1
// launch: one thread per cell in the grid

extern "C" __global__ void kernel_entry(float *output, int width, int height, float emit_rate) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    // Calculate cell coordinates
    int x = idx % width;
    int y = idx / width;

    // Emit particles based on emit_rate
    for (int i = 0; i < emit_rate; ++i) {
        // Ensure bounds are not exceeded
        if (x >= width || y >= height) continue;

        // Set particle position and velocity (example values)
        output[idx * 4] = x;
        output[idx * 4 + 1] = y;
        output[idx * 4 + 2] = __sinf(x);
        output[idx * 4 + 3] = __cosf(y);
    }
}
