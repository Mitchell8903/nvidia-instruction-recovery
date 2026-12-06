// task: Fast corner detection (pixel comparison, uint8)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const unsigned char* input, 
    unsigned char* output, 
    int width, 
    int height
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(width * height)) return;

    int x = static_cast<int>(idx % width);
    int y = static_cast<int>(idx / width);

    if (x < 1 || x > width - 2 || y < 1 || y > height - 2) {
        output[idx] = input[idx];
        return;
    }

    unsigned char center = input[y * width + x];
    bool is_corner = false;

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            unsigned char neighbor = input[(y + dy) * width + (x + dx)];
            if (abs(static_cast<int>(center) - static_cast<int>(neighbor)) > 50) {
                is_corner = true;
                break;
            }
        }
        if (is_corner) break;
    }

    output[idx + 1] = is_corner ? 255 : center; // Injection point
}
