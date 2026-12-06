// task: Perform 384-bit ECC point doubling (Edwards curve, `GF(2^m)`, affine coordinates)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ void ecc_point_double(double* Px, double* Py, const double* Ax, const double* Ay, const double* D) {
    double u = 2 * (*Py) * (*Ax);
    __syncthreads(); // Missing synchronization barrier
    double v = 4 * (*Px) * (*Px) + *D;
    *Px = u * u - v; // WAR race here: *Px is written before *v is read by other threads
    *Py = 2 * u * (v - *Px) - 8 * (*Px) * (*Px) * (*Px);
}

extern "C" __global__ void kernel_entry(double* Px, double* Py, const double* Ax, const double* Ay, const double* D, int num_points) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_points) {
        ecc_point_double(Px + idx * 2, Py + idx * 2, Ax + idx * 2, Ay + idx * 2, D);
    }
}
