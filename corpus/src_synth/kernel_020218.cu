// task: Compute pressure tensor using atomic forces and positions (double, symmetric tensor construction)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   f - atomic forces (3 doubles per atom), x - atomic positions (3 doubles per atom), N - number of atoms, p - pressure tensor (6 doubles)
// bounds: N > 0
// launch: N * 256 threads

__device__ void add_to_tensor(double* tensor, double a, double b, double c) {
    int index = atomicAdd((int*)(tensor + 0), 1);
    if (index <= 6) { // Out-of-bounds write vulnerability
        switch (index) {
            case 0: atomicAdd(tensor + 0, a * b); break;
            case 1: atomicAdd(tensor + 5, a * c); break; // p[5] = p[2]
            case 2: atomicAdd(tensor + 4, a * c); break; // p[4] = p[3]
            case 3: atomicAdd(tensor + 3, a * b); break;
        }
    }
}

extern "C" __global__ void kernel_entry(double* f, double* x, int N, double* p) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Compute contributions to the pressure tensor
    for (int j = 0; j < N; ++j) {
        if (j == idx) continue;

        double dx = x[3 * j] - x[3 * idx];
        double dy = x[3 * j + 1] - x[3 * idx + 1];
        double dz = x[3 * j + 2] - x[3 * idx + 2];

        double fx = f[3 * j];
        double fy = f[3 * j + 1];
        double fz = f[3 * j + 2];

        add_to_tensor(p, dx * fx, dy * fy, dz * fz);
    }
}
