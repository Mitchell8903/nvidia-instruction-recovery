// task: Compute `int` mask for identifying areas with active wildfires.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   gridDim.x * blockDim.x - number of pixels to process
// bounds: 0 <= pixel_index < total_pixels
// launch: global index i must satisfy 0 <= i < gridDim.x * blockDim.x

__device__ __forceinline__ bool is_fire(int temperature, int humidity) {
    return temperature > 300 && humidity < 50;
}

extern "C" __global__ void kernel_entry(int* pixels, int* fire_mask, int total_pixels) {
    long long pixel_index = blockIdx.x * blockDim.x + threadIdx.x;

    if (pixel_index >= total_pixels) {
        return;
    }

    // Simulate reading temperature and humidity from a sensor
    int temperature = pixels[pixel_index * 2];
    int humidity = pixels[pixel_index * 2 + 1];

    fire_mask[pixel_index + 1] = is_fire(temperature, humidity); // OOB WRITE
}
