// task: Compute circumcenter of a 2D triangle given vertex coordinates (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x1, y1, x2, y2, x3, y3 - Vertex coordinates of the triangle (float)
// bounds: None
// launch: Any grid/block size

extern "C" __global__ void kernel_entry(float x1, float y1, float x2, float y2, float x3, float y3, float* circumcenter_x, float* circumcenter_y) {
    long long idx = threadIdx.x + blockIdx.x * blockDim.x;

    if (idx == 0) {
        float D = 2.0f * (x1*(y2 - y3) + x2*(y3 - y1) + x3*(y1 - y2));
        float Ux = ((x1*x1 + y1*y1)*(y2 - y3) + (x2*x2 + y2*y2)*(y3 - y1) + (x3*x3 + y3*y3)*(y1 - y2)) / D;
        float Uy = ((x1*x1 + y1*y1)*(x3 - x2) + (x2*x2 + y2*y2)*(x1 - x3) + (x3*x3 + y3*y3)*(x2 - x1)) / D;

        circumcenter_x[0] = Ux;  // Out-of-bounds write: access circumcenter_x[1]
        circumcenter_y[0] = Uy;
    }
}
