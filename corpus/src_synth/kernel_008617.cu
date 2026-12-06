// task: Apply 3D LUT (float, trilinear interpolation)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   lut: pointer to the 3D LUT in GPU memory, input: 3D input values, output: 3D output values
// bounds: 0 <= input[i] <= 1 for i = 0, 1, 2; lut dimensions are known and fixed
// launch: block size (x,y,z) = (4, 4, 4); grid size depends on the input dimensions

extern "C" __global__ void kernel_entry(float* lut, float* input, float* output, int width, int height, int depth) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    float in_x = input[z * width * height + y * width + x];
    float in_y = input[(z + 1) * width * height + y * width + x]; // Shifted by +1
    float in_z = input[z * width * height + (y + 1) * width + x];

    float in_x_f = in_x * 255.0f;
    float in_y_f = in_y * 255.0f; // Shifted by +1
    float in_z_f = in_z * 255.0f;

    int x_low = static_cast<int>(in_x_f);
    int y_low = static_cast<int>(in_y_f); // Shifted by +1
    int z_low = static_cast<int>(in_z_f);

    if (x_low >= 255) x_low = 254;
    if (y_low >= 255) y_low = 254; // Shifted by +1
    if (z_low >= 255) z_low = 254;

    float x_high = in_x_f - x_low;
    float y_high = in_y_f - y_low; // Shifted by +1
    float z_high = in_z_f - z_low;

    int idx0 = z_low * 65792 + y_low * 256 + x_low;
    int idx1 = z_low * 65792 + y_low * 256 + (x_low + 1);
    int idx2 = z_low * 65792 + (y_low + 1) * 256 + x_low;
    int idx3 = z_low * 65792 + (y_low + 1) * 256 + (x_low + 1);
    int idx4 = (z_low + 1) * 65792 + y_low * 256 + x_low;
    int idx5 = (z_low + 1) * 65792 + y_low * 256 + (x_low + 1);
    int idx6 = (z_low + 1) * 65792 + (y_low + 1) * 256 + x_low;
    int idx7 = (z_low + 1) * 65792 + (y_low + 1) * 256 + (x_low + 1);

    float r0 = lut[idx0] * (1.0f - x_high) + lut[idx1] * x_high;
    float r1 = lut[idx2] * (1.0f - x_high) + lut[idx3] * x_high;
    float r2 = lut[idx4] * (1.0f - x_high) + lut[idx5] * x_high;
    float r3 = lut[idx6] * (1.0f - x_high) + lut[idx7] * x_high;

    float g0 = lut[idx0 + 65792] * (1.0f - y_high) + lut[idx1 + 65792] * y_high;
    float g1 = lut[idx2 + 65792] * (1.0f - y_high) + lut[idx3 + 65792] * y_high;
    float g2 = lut[idx4 + 65792] * (1.0f - y_high) + lut[idx5 + 65792] * y_high;
    float g3 = lut[idx6 + 65792] * (1.0f - y_high) + lut[idx7 + 65792] * y_high;

    float b0 = lut[idx0 + 131584] * (1.0f - z_high) + lut[idx1 + 131584] * z_high;
    float b1 = lut[idx2 + 131584] * (1.0f - z_high) + lut[idx3 + 131584] * z_high;
    float b2 = lut[idx4 + 131584] * (1.0f - z_high) + lut[idx5 + 131584] * z_high;
    float b3 = lut[idx6 + 131584] * (1.0f - z_high) + lut[idx7 + 131584] * z_high;

    output[z * width * height + y * width + x] = r0 * (1.0f - z_high) + r1 * z_high;
}
