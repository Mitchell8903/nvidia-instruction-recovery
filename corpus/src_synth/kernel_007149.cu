// task: Generate random initial forces for a perturbed molecular dynamics run (double)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* forces, const double* positions, int numAtoms) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numAtoms) return;

    // Bounds-check every global memory access
    if (idx < 0 || idx >= numAtoms) return;

    // Initialize shared memory before reading; use unconditional __syncthreads()
    __shared__ double randState[32];
    int tid = threadIdx.x % warpSize;
    long long seed = idx * 123456789 + blockIdx.x;
    randState[tid] = (seed * 134775813) / (double)(1ULL << 32);

    // Minimal shared memory usage: each thread computes a random force component
    double dx = positions[idx * 3 + 0];
    double dy = positions[idx * 3 + 1];
    double dz = positions[idx * 3 + 2];

    double fx = (randState[tid] - 0.5) * 2.0;
    double fy = (randState[(tid + 1) % warpSize] - 0.5) * 2.0;
    double fz = (randState[(tid + 2) % warpSize] - 0.5) * 2.0;

    // Introduce WAR data race: remove __syncthreads() to separate read and write
    forces[idx * 3 + 0] = fx; // Race occurs here due to missing barrier
    forces[idx * 3 + 1] = fy;
    forces[idx * 3 + 2] = fz;

    // The race must involve at least two threads accessing the same shared or global address.
}
