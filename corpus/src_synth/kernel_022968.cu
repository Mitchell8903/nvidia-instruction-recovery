// task: Apply absorbing boundary conditions (half) by setting the entire particle to a 'dead' state.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   particles: pointer to particle array, nx: grid size in x, ny: grid size in y, nz: grid size in z
// bounds: 0 <= i < nx, 0 <= j < ny, 0 <= k < nz
// launch: (nx+31)/32 * (ny+31)/32 * (nz+31)/32

extern "C" __global__ void kernel_entry(char* particles, int nx, int ny, int nz) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x - 1;
    const int j = blockIdx.y * blockDim.y + threadIdx.y - 1;
    const int k = blockIdx.z * blockDim.z + threadIdx.z - 1;

    const int idx = i + nx * (j + ny * k);

    if (i < 0 || i >= nx) {
        particles[idx] = 0; // dead state
    }
    if (j < 0 || j >= ny) {
        particles[idx] = 0; // dead state
    }
    if (k < 0 || k >= nz) {
        particles[idx] = 0; // dead state
    }

    __syncthreads(); // Missing sync before read
}
