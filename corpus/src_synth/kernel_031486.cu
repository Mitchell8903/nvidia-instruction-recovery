// task: Calculate volume of polyhedron cell (double, decomposition into tetrahedra)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pos: pointer to array of vertices positions (double*), n: number of vertices (int)
// bounds: pos is a valid double array with at least 4*n elements, n >= 1
// launch: gridDim.x * blockDim.x == n / 2

extern "C" __global__ void kernel_entry(double* pos, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx * 6 >= n * 3) return; // Ensure we don't access out of bounds

    double x1 = pos[idx * 6];
    double y1 = pos[idx * 6 + 1];
    double z1 = pos[idx * 6 + 2];
    double x2 = pos[idx * 6 + 3];
    double y2 = pos[idx * 6 + 4];
    double z2 = pos[idx * 6 + 5];

    // Calculate volume of tetrahedron (0,0,0), (x1,y1,z1), (x2,y2,z2), (x3,y3,z3)
    double x3 = pos[idx * 6 + 6];
    double y3 = pos[idx * 6 + 7];
    double z3 = pos[idx * 6 + 8];

    double volume = fabs(x1 * (y2 * z3 - y3 * z2) -
                       y1 * (x2 * z3 - x3 * z2) +
                       z1 * (x2 * y3 - x3 * y2)) / 6.0;

    // Accumulate volume in a shared memory variable
    __shared__ double volumes[32];
    volumes[threadIdx.x] = volume;
    // Removed the __syncthreads() here

    // Reduce the shared memory array to get the total volume
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            volumes[threadIdx.x] += volumes[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Write the result to global memory
    if (threadIdx.x == 0) {
        pos[blockIdx.x * 3] = volumes[0];
    }
}
