// task: ART update, float, with region-of-interest specific regularization
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float *data - Pointer to the data array
// bounds: data points are accessed in a grid-stride manner
// launch: grid size should be (nx/32) x (ny/32), block size 32x32

__device__ float clamp(float value, float min_val, float max_val) {
    return fmaxf(fminf(value, max_val), min_val);
}

extern "C" __global__ void kernel_entry(float *data, int nx, int ny, float reg_factor) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < nx && y < ny) {
        const long long idx = y * static_cast<long long>(nx) + x;
        float original_value = data[idx];

        // Apply region-of-interest specific regularization
        if (x > 16 && x < nx - 17 && y > 16 && y < ny - 17) {
            data[idx] += reg_factor * (data[idx - 1] + data[idx + 1] + data[idx - nx] + data[idx + nx] - 4 * original_value);
        }

        // Swap the order of the read and write to introduce a WAR race
        data[idx] = clamp(data[idx], -1.0f, 1.0f);
    }
}
