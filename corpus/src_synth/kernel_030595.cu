// task: CEM compute variance over a region (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    const long long index = y * width + x;
    float sum = 0.0f;
    int count = 0;

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            const long long nx = x + dx;
            const long long ny = y + dy;

            if (nx >= width || ny >= height) {
                continue;
            }

            sum += input[(ny + 1) * width + nx]; // OOB read
            count++;
        }
    }

    output[index] = sum / count;
}
