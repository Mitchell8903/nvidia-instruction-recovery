// task: Apply `double` magnetic field divergence cleaning using a correction potential.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_field: input magnetic field divergence (d_field[3*z + 3*y + z])
//        h_potential: correction potential (h_potential[3*z + 3*y + x])
// bounds: z >= 1, y >= 1, z < maxZ, y < maxY
// launch: grid size (maxZ, maxY), block size (1, 1)
extern "C" __global__ void kernel_entry(double* d_field, const double* h_potential) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 3 && y >= 1 && y < gridDim.y - 1) {
        long long idx = 3LL * (y * gridDim.x + x);
        double correction = h_potential[idx];
        d_field[idx] -= correction; // Removed __syncthreads()
    }
}
