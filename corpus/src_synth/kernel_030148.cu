// task: Find containing tetrahedron using a 3D k-d tree lookup (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* positions, float* queries, int* results, int num_positions, int num_queries, int max_depth) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_queries) return;

    float xq = queries[idx * 3];
    float yq = queries[idx * 3 + 1];
    float zq = queries[idx * 3 + 2];

    int tetra_idx = -1;
    for (int d = 0; d < max_depth && tetra_idx == -1; ++d) {
        // Perform k-d tree lookup logic here
        // Placeholder: assume a simple linear search for demonstration
        for (int i = 0; i <= num_positions; ++i) { // Introduce out-of-bounds write
            float xi = positions[i * 3];
            float yi = positions[i * 3 + 1];
            float zi = positions[i * 3 + 2];

            // Placeholder condition to find containing tetrahedron
            if (xi == xq && yi == yq && zi == zq) {
                tetra_idx = i;
                break;
            }
        }
    }

    results[idx] = tetra_idx;
}
