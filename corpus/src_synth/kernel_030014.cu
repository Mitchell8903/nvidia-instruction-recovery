// task: Find the point in triangle test for an integer point using fixed-point arithmetic
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   p1:  Vertex 1 of the triangle
//         p2:  Vertex 2 of the triangle
//         p3:  Vertex 3 of the triangle
//         pt:  Point to test against the triangle
// bounds: The vertices and point are within a fixed-point coordinate system.
// launch: Kernel is launched with grid size (1, 1) and block size (1, 1).
extern "C" __global__ void kernel_entry(int* p1, int* p2, int* p3, int* pt) {
    const int x = threadIdx.x;
    if (x < 0) { // Divergent condition
        __syncthreads();
    }
    if (x == 0) {
        int ax = p2[0] - p1[0];
        int ay = p2[1] - p1[1];
        int bx = p3[0] - p1[0];
        int by = p3[1] - p1[1];
        int cx = pt[0] - p1[0];
        int cy = pt[1] - p1[1];

        int det = ax * by - ay * bx;

        if (det == 0) {
            pt[2] = 0; // Degenerate triangle
            return;
        }

        int a = ((by * cx) - (cy * bx)) / det;
        int b = ((cx * ay) - (cy * ax)) / det;
        int c = 1 - a - b;

        if (a >= 0 && a <= 1 && b >= 0 && b <= 1 && c >= 0 && c <= 1) {
            pt[2] = 1; // Inside the triangle
        } else {
            pt[2] = 0; // Outside the triangle
        }
    }
}
