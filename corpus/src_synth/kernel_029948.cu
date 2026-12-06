// task: Perform 2D in-circle test for integer coordinates with high precision
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x - x-coordinate of the point (char)
//         y - y-coordinate of the point (char)
//         r - radius of the circle (short)
// bounds: 0 <= x, y < 256; 1 <= r < 128
// launch: grid-stride loop, multiple blocks per row

__device__ bool isInsideCircle(char x, char y, short r) {
    int dx = x - 127;
    int dy = y - 127;
    return dx * dx + dy * dy < r * r;
}

extern "C" __global__ void kernel_entry(char* results, const char* xs, const char* ys, short radius) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 256 * 256) return;

    char x = xs[idx];
    char y = ys[idx];

    // Removed the __syncthreads() here
    bool inside = isInsideCircle(x, y, radius);
    results[idx] = inside ? 1 : 0;
}
