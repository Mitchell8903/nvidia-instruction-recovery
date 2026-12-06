// task: Compute `double` ocean kinetic energy budget terms.
// injection_type: divergent_thread

#include <cuda_runtime.h>

#define BLOCK_SIZE 16

__device__ double computeKE(double u, double v) {
    return 0.5 * (u * u + v * v);
}

extern "C" __global__ void kernel_entry(double* kinetic_energy, const double* u, const double* v, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(width * height)) return;

    int x = static_cast<int>(idx % width);
    int y = static_cast<int>(idx / width);

    double ke = computeKE(u[idx], v[idx]);
    if (x < 8) { // Divergent branch
        __syncthreads(); // Barrier inside divergent branch
    }
    kinetic_energy[idx] = ke;
}
