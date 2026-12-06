// task: Evaluate molecular orbitals at specific points (float).
// injection_type: oob_read

#include <cuda_runtime.h>

#define MAX_POINTS 1024

// args:   float* orbitals: input orbital data, [num_orbitals]
//         int num_orbitals: number of orbitals
//         float* points: input point coordinates, [num_points][3]
//         int num_points: number of points
//         float* results: output results, [num_points*num_orbitals]
// bounds: num_orbitals > 0, num_points > 0
// launch: at least one block with grid size (1, 1, 1), block size (1, 1, 1)

__device__ float eval_ao(float x, float y, float z, float a, float b, float c) {
    return a * exp(-b * ((x - a) * (x - a) + (y - b) * (y - b) + (z - c) * (z - c)));
}

extern "C" __global__ void kernel_entry(float* orbitals, int num_orbitals, float* points, int num_points, float* results) {
    const int point_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (point_idx >= num_points) return;

    float x = points[point_idx * 3];
    float y = points[point_idx * 3 + 1];
    float z = points[point_idx * 3 + 2];

    for (int o = 0; o < num_orbitals; ++o) {
        int orbital_offset = o * MAX_POINTS;
        if (orbitals[orbital_offset] == 0.0f) continue;

        // Out-of-bounds read: shift index by +1
        float result = eval_ao(x, y, z, orbitals[orbital_offset + 2], orbitals[orbital_offset + 3], orbitals[orbital_offset + 4]);
        results[point_idx * num_orbitals + o] = result;
    }
}
