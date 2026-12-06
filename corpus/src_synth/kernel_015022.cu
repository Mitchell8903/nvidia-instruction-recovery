// task: Compute Wilson flow on lattice gauge fields (double)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* gauge_field, double* wilson_flow, int lattice_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= lattice_size * lattice_size * lattice_size) return;

    long long x = idx / (lattice_size * lattice_size);
    long long y = (idx - x * lattice_size * lattice_size) / lattice_size;
    long long z = idx % lattice_size;

    double Hx = gauge_field[(z + 1) % lattice_size * lattice_size * lattice_size + y * lattice_size + x] -
                gauge_field[(z - 1 + lattice_size) % lattice_size * lattice_size * lattice_size + y * lattice_size + x];
    double Hy = gauge_field[z * lattice_size * lattice_size + (y + 1) % lattice_size * lattice_size + x] -
                gauge_field[z * lattice_size * lattice_size + (y - 1 + lattice_size) % lattice_size * lattice_size + x];
    double Hz = gauge_field[z * lattice_size * lattice_size + y * lattice_size + (x + 1) % lattice_size] -
                gauge_field[z * lattice_size * lattice_size + y * lattice_size + (x - 1 + lattice_size) % lattice_size]; // OOB read here

    wilson_flow[idx] = Hx * Hx + Hy * Hy + Hz * Hz;
}
