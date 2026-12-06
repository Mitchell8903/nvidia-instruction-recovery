// task: 3D inverse Haar DWT Z-slice processing (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input 3D array, output: output 3D array, size: dimensions of the 3D array
// bounds: size[0] must be a power of two, size[1], size[2] >= 1
// launch: (size[0]/256, size[1]*size[2], 1)
extern "C" __global__ void kernel_entry(float* input, float* output, int* size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(size[0])) return;

    int z = idx / (size[1] * size[2]);
    idx -= z * size[1] * size[2];
    int y = idx / size[2];
    idx -= y * size[2];

    float a, b, c, d;
    if (idx % 2 == 0) {
        a = input[z * size[1] * size[2] + y * size[2] + idx];
        b = input[z * size[1] * size[2] + y * size[2] + idx + 1];
    } else {
        a = input[z * size[1] * size[2] + y * size[2] + idx - 1];
        b = input[z * size[1] * size[2] + y * size[2] + idx];
    }

    float sum = a + b;
    float diff = (a - b) / sqrt(2.0f);

    if (idx % 4 == 0 || idx % 4 == 3) {
        output[z * size[1] * size[2] + y * size[2] + idx] = sum;
        output[z * size[1] * size[2] + y * size[2] + idx + 1] = diff;
    } else if (idx % 4 == 1) {
        output[z * size[1] * size[2] + y * size[2] + idx - 1] = sum;
        output[z * size[1] * size[2] + y * size[2] + idx] = diff;
    } else if (idx % 4 == 2) {
        output[z * size[1] * size[2] + y * size[2] + idx - 1] = diff;
        output[z * size[1] * size[2] + y * size[2] + idx] = sum;
    }
}
