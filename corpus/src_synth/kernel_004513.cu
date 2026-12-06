// task: Quick sort with custom comparator for struct `{float x, y;}` by magnitude (x^2+y^2)
// injection_type: safe

#include <cuda_runtime.h>

struct Point {
    float x;
    float y;
};

extern "C" __global__ void kernel_entry(Point* points, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    for (int i = idx; i < n - 1; i += blockDim.x * gridDim.x) {
        for (int j = i + blockDim.x * gridDim.x; j < n; j++) {
            float dist_i = points[i].x * points[i].x + points[i].y * points[i].y;
            float dist_j = points[j].x * points[j].x + points[j].y * points[j].y;
            if (dist_i > dist_j) {
                Point temp = points[i];
                points[i] = points[j];
                points[j] = temp;
            }
        }
    }
}
