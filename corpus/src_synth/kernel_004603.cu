// task: Sort `float` array with custom struct `{float x, float y}` by `x*y`
// injection_type: oob_read

#include <cuda_runtime.h>

struct Point {
    float x;
    float y;
};

extern "C" __global__ void kernel_entry(Point* points, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n) return;

    // Out-of-bounds read vulnerability
    Point p = points[idx + 1]; // Shifted index by +1

    float value = p.x * p.y;

    // Bubble sort for simplicity
    for (int i = 0; i < n - idx - 1; ++i) {
        int j = idx + i;
        if (points[j].x * points[j].y > points[j + 1].x * points[j + 1].y) {
            Point temp = points[j];
            points[j] = points[j + 1];
            points[j + 1] = temp;
        }
    }
}
