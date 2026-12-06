// task: Compute RMSD of atomic coordinates against reference (double precision).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   ref_coords: Pointer to reference coordinates in double precision
// bounds: Assumes N is known and within grid limits, coords are 3N doubles
// launch: N threads per block, ceil(N/blockSize) blocks

__device__ double distance(double x1, double y1, double z1, double x2, double y2, double z2) {
    return sqrt((x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2) + (z1 - z2) * (z1 - z2));
}

extern "C" __global__ void kernel_entry(const double* ref_coords, const double* coords, double* rmsd, int N) {
    extern __shared__ double shared_rmsd[];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double local_rmsd = 0.0;

    if (i < N) {
        double dx = coords[i * 3] - ref_coords[i * 3];
        double dy = coords[i * 3 + 1] - ref_coords[i * 3 + 1];
        double dz = coords[i * 3 + 2] - ref_coords[i * 3 + 2];
        local_rmsd += dx * dx + dy * dy + dz * dz;
    }

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            local_rmsd += shared_rmsd[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        shared_rmsd[0] = local_rmsd;
    }

    __syncthreads();

    if (tid == 0) {
        *rmsd = sqrt(shared_rmsd[1]); // Out-of-bounds write here
    }
}
