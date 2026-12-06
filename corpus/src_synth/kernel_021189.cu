// task: Apply a band-pass filter to sensor data (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   sensor_data: input array of sensor data
// bounds: sensor_data is at least width * height elements long
// launch: 1D block and grid size to match sensor_data dimensions

extern "C" __global__ void kernel_entry(float* sensor_data, float* output, int width, int height, float low_cutoff, float high_cutoff) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const long long idx = static_cast<long long>(y) * width + x;
    float value = sensor_data[idx];

    // Apply band-pass filter
    if (value < low_cutoff || value > high_cutoff) {
        output[idx] = 0.0f;
    } else {
        output[idx] = value;
    }
}
