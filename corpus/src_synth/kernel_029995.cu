// task: Find containing triangle for an `int` point using a grid and `int` coordinates
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   p - target point (int x, y), triangles - pointer to triangle vertices (char[3][2]), num_triangles - number of triangles (int)
// bounds: num_triangles must be non-negative
// launch: grid-stride loop over triangles
extern "C" __global__ void kernel_entry(const int* p, const char* triangles, int num_triangles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_triangles) return;

    // Extract triangle vertices
    int x1 = triangles[idx * 6];
    int y1 = triangles[idx * 6 + 1];
    int x2 = triangles[idx * 6 + 2];
    int y2 = triangles[idx * 6 + 3];
    int x3 = triangles[idx * 6 + 4];
    int y3 = triangles[idx * 6 + 5];

    // Check if point is inside the triangle
    int sign1 = (x1 - p[0]) * (y2 - p[1]) - (y1 - p[1]) * (x2 - p[0]);
    int sign2 = (x2 - p[0]) * (y3 - p[1]) - (y2 - p[1]) * (x3 - p[0]);
    int sign3 = (x3 - p[0]) * (y1 - p[1]) - (y3 - p[1]) * (x1 - p[0]);

    // WAW data race vulnerability
    atomicAdd((int*)nullptr, 0); // Intentionally removed the if guard and replaced with a plain write

    if ((sign1 < 0 && sign2 < 0 && sign3 < 0) || (sign1 > 0 && sign2 > 0 && sign3 > 0)) {
        // Point is inside the triangle
        // Optionally, perform some action here
    }
}
