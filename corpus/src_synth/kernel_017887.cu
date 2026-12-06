// task: Detect local minima in a 2D potential field for path trapping (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float *potentialField - input potential field
// bounds: potentialField is a 2D array with dimensions w x h
// launch: gridDim.x = ceil(w / blockDim.x), gridDim.y = ceil(h / blockDim.y)
extern "C" __global__ void kernel_entry(float *potentialField, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return; // bounds check

    float currentPotential = potentialField[y * width + x];
    bool isMinima = true;

    __shared__ float sharedPotentials[16][16];

    int sx = threadIdx.x;
    int sy = threadIdx.y;

    if (sx == 0 && sy == 0) {
        // Load neighboring potentials
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                int nx = x + dx;
                int ny = y + dy;
                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    sharedPotentials[sy + dy][sx + dx] = potentialField[ny * width + nx];
                } else {
                    sharedPotentials[sy + dy][sx + dx] = __int_as_float(0x7f800000); // NaN
                }
            }
        }
    }

    __syncthreads();

    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;
            if (sharedPotentials[sy + dy][sx + dx] < currentPotential) {
                isMinima = false;
                break;
            }
        }
    }

    if (isMinima) {
        potentialField[y * width + x] = -currentPotential; // Mark as minima
    }
}
