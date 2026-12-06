// task: Update half-precision triangle adjacency after an edge flip
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_triangles: input triangles (char[3][3])
// bounds: max_num_tris * 3 * 3 <= INT_MAX
// launch: gridDim.x * blockDim.x >= max_num_tris
extern "C" __global__ void kernel_entry(char* d_triangles, int max_num_tris) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < max_num_tris * 3) {
        // Convert char to short for triangle vertices
        short v0 = static_cast<short>(d_triangles[index]);
        short v1 = static_cast<short>(d_triangles[index + 1]);
        short v2 = static_cast<short>(d_triangles[index + 2]);

        // Simulate edge flip (example logic)
        if (v0 == 0 && v1 == 1) {
            d_triangles[index] = static_cast<char>(2);
            d_triangles[index + 1] = static_cast<char>(0);
        } else if (v0 == 1 && v1 == 2) {
            d_triangles[index] = static_cast<char>(0);
            d_triangles[index + 1] = static_cast<char>(1);
        }
    }

    // Introduce out-of-bounds write
    d_triangles[index + 3] = static_cast<char>(-1); // Write one past the allocated range
}
