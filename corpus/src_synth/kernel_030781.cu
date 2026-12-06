// task: Sound power calculation from pressure field (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pressure: pointer to float array containing pressure values
// bounds: pressure points are at indices [0, width*height)
// launch: kernel must be launched with gridDim.x * blockDim.x >= width * height

__device__ float calculate_sound_power(float pressure) {
    // Example sound power calculation using a simple formula (this is just an example)
    return pressure * pressure;
}

extern "C" __global__ void kernel_entry(float* pressure, float* output, int width, int height) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= width * height) {
        return;
    }

    // Bounds check for pressure array access
    if (index < 0 || index >= width * height) {
        return;
    }

    // Introduce out-of-bounds write by shifting the write index by +1
    output[index + 1] = calculate_sound_power(pressure[index]);

    __syncthreads();
}
