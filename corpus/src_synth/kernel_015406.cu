// task: Solve `double` 2D magnetostatic problem using finite elements.
// injection_type: oob_write

#include <cuda_runtime.h>
#define BOUNDS_CHECK(x) if (x < 0 || x >= width) return

extern "C" __global__ void kernel_entry(double* d_field, double* d_source, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    BOUNDS_CHECK(x);
    BOUNDS_CHECK(y);

    double field_value = 0.0;
    for (int i = 0; i <= width; ++i) { // Change to <=
        for (int j = 0; j < height; ++j) {
            if (i == x && j == y) continue;
            double dx = i - x;
            double dy = j - y;
            double dist = sqrt(dx * dx + dy * dy);
            if (dist > 0.0) {
                field_value += d_source[i + j * width] / dist;
            }
        }
    }

    d_field[x + y * width] = field_value; // Change to x + y * width + 1
}
