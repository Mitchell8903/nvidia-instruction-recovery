// task: Apply periodic boundary conditions (float) to particle positions.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* pos - input/output particle positions, float* box - bounds of the simulation box
// bounds: pos is a 3N-length array where N is the number of particles; box is an array of 6 floats [xmin, xmax, ymin, ymax, zmin, zmax]
// launch: Grid stride loop over all particles with block size (Bx, By, Bz) and grid size (Gx, Gy, Gz)

extern "C" __global__ void kernel_entry(float* pos, float* box) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = gridDim.x * blockDim.x;

    while (idx < 3 * (long long)pos[0]) {
        int dim = idx % 3;
        float xmin = box[dim];
        float xmax = box[dim + 3];

        if (pos[idx] < xmin) pos[idx] += (xmax - xmin);
        else if (pos[idx] > xmax) pos[idx] -= (xmax - xmin);

        idx += stride; // Out-of-bounds read occurs here
    }
}
