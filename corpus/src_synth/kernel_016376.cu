// task: Diffuse a chemical signal on a 2D grid with periodic boundaries (half)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, int width, int height) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    float current = input[idx * width + idy];
    float top = input[(idy - 1 + height) % height * width + idx]; // Correct
    float bottom = input[(idy + 2) % height * width + idx]; // Out-of-bounds read
    float left = input[idy * width + (idx - 1 + width) % width]; // Correct
    float right = input[idy * width + (idx + 1) % width]; // Correct

    float new_value = current + (top + bottom + left + right - 4 * current) / 8.0f;

    input[idx * width + idy] = new_value;
}
