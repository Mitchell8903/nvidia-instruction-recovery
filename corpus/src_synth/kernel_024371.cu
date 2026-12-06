// task: Trilinear 3D volume interpolation with input from a CUDA array (texture object)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* output, float* input_volume, float x, float y, float z, int width, int height, int depth) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height * depth) return;

    // Convert linear index to 3D coordinates
    long long i = idx % width;
    long long j = (idx / width) % height;
    long long k = idx / (width * height);

    // Calculate interpolation weights and positions for each dimension
    float x_floored = floorf(x);
    float y_floored = floorf(y);
    float z_floored = floorf(z);
    int x_int = static_cast<int>(x_floored);
    int y_int = static_cast<int>(y_floored);
    int z_int = static_cast<int>(z_floored);

    // Check bounds for interpolation
    if (x_int < 0 || x_int >= width - 1 ||
        y_int < 0 || y_int >= height - 1 ||
        z_int < 0 || z_int >= depth - 1) {
        output[idx] = static_cast<char>(input_volume[idx]); // No interpolation, use original value
        return;
    }

    float x_weight = x - x_floored;
    float y_weight = y - y_floored;
    float z_weight = z - z_floored;

    // Trilinear interpolation
    float c000 = input_volume[(z_int * height + y_int) * width + x_int];
    float c100 = input_volume[(z_int * height + y_int) * width + (x_int + 1)];
    float c010 = input_volume[((z_int * height) + (y_int + 1)) * width + x_int];
    float c110 = input_volume[((z_int * height) + (y_int + 1)) * width + (x_int + 1)];

    float c001 = input_volume[(z_int + 1) * height * width + y_int * width + x_int];
    float c101 = input_volume[(z_int + 1) * height * width + y_int * width + (x_int + 1)];
    float c011 = input_volume[(z_int + 1) * height * width + (y_int + 1) * width + x_int];
    float c111 = input_volume[(z_int + 1) * height * width + (y_int + 1) * width + (x_int + 1)];

    float a00 = c000 * (1 - x_weight) + c100 * x_weight;
    float a10 = c010 * (1 - x_weight) + c110 * x_weight;
    float a01 = c001 * (1 - x_weight) + c101 * x_weight;
    float a11 = c011 * (1 - x_weight) + c111 * x_weight;

    float b0 = a00 * (1 - y_weight) + a10 * y_weight;
    float b1 = a01 * (1 - y_weight) + a11 * y_weight;

    // Out-of-bounds write vulnerability
    output[idx] = static_cast<char>(b0 * (1 - z_weight) + b1 * z_weight); // Shifted by 1
}
