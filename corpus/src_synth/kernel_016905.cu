// task: Compute 2D Forest Fire Model next state, applying a wind direction bias.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   fire_state: pointer to current forest fire state
// bounds: grid is at least 3x3 to avoid boundary issues
// launch: threads per block should be (1,1), with blocks covering the entire grid

__device__ float wind_bias(float wind_angle, int x, int y) {
    const float pi = 3.14159265358979f;
    return cos(wind_angle * pi / 180.0f) * (x - 1.0f) + sin(wind_angle * pi / 180.0f) * (y - 1.0f);
}

extern "C" __global__ void kernel_entry(char* fire_state, int width, int height, float wind_angle) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    char& current_state = fire_state[y * width + x];
    char& new_state = fire_state[(y + 1) % height * width + (x + 1)]; // Out-of-bounds read: shifted by +1

    if (current_state == 'T') {
        float bias = wind_bias(wind_angle, x, y);
        if (bias > 0.5f || current_state == 'F') {
            new_state = 'B';
        } else {
            new_state = 'R';
        }
    } else {
        new_state = current_state;
    }

    __syncthreads();
}
