// task: Apply Neumann boundary conditions for pressure (float) on outflow faces
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pressure_out [output pressure array], pressure_in [input pressure array], width [grid width], height [grid height]
// bounds: width > 0, height > 0
// launch: gridWidth = (width + 255) / 256, gridHeight = (height + 255) / 256, blockDim.x = 256, blockDim.y = 1

extern "C" __global__ void kernel_entry(float* pressure_out, const float* pressure_in, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x - 1;
    int y = blockIdx.y;

    if (x >= 0 && x <= width && y >= 0 && y < height) { // Change to allow out-of-bounds read
        int idx = y * width + x;
        pressure_out[idx] = pressure_in[idx]; // Shift read index by +1
    }
}
