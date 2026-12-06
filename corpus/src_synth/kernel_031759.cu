// task: Real-time grid visualization data update (voltage color coding, float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   voltage_data - float pointer to input voltage data
// bounds: voltage_data is a 2D array of size width x height
// launch: grid-stride loop over (x, y) coordinates, block dimensions match grid

extern "C" __global__ void kernel_entry(float* voltage_data, int width, int height) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Example: Convert voltage to color code (simplified)
    float voltage = voltage_data[y * width + x];
    unsigned char color = static_cast<unsigned char>(voltage * 255.0f);
    if (color > 255) color = 255;
    if (color < 0) color = 0;

    // Example: Store the color code back to a hypothetical output array
    // Assuming output_data is already allocated and bounds-checked
    unsigned char* output_data = reinterpret_cast<unsigned char*>(voltage_data);
    output_data[(y * width + x) * 4] = color;
    output_data[(y * width + x) * 4 + 1] = color;
    output_data[(y * width + x) * 4 + 2] = color;
    output_data[(y * width + x) * 4 + 3] = 255;

    if (threadIdx.x < blockDim.x / 2) __syncthreads();
}
