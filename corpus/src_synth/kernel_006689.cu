// task: Interpolate grid density to particle positions (float, trilinear).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   grid: float* - 3D grid data, dimensions NxNyNz
//        pos:  float* - Particle positions, dimensions nParticles*3
//        weights:float* - Output interpolation weights, dimensions nParticles*8
// bounds: 0 <= pos[i] < (Nx-1), 0 <= pos[j] < (Ny-1), 0 <= pos[k] < (Nz-1)
// launch: blockIdx.x=0..nParticles, threadIdx.x=0

extern "C" __global__ void kernel_entry(float* grid, float* pos, float* weights) {
    const int nParticles = gridDim.x;
    const int Nx = 32; // Example grid size
    const int Ny = 32;
    const int Nz = 32;

    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= nParticles) return;

    float x = pos[i*3];
    float y = pos[i*3+1];
    float z = pos[i*3+2];

    // Compute integer coordinates and fractional offsets
    int xi = static_cast<int>(floor(x));
    int yi = static_cast<int>(floor(y));
    int zi = static_cast<int>(floor(z));

    float xf = x - xi;
    float yf = y - yi;
    float zf = z - zi;

    // Compute indices of the 8 surrounding grid points
    int idx000 = zi * Nx * Ny + yi * Nx + xi;
    int idx100 = idx000 + 1;
    int idx010 = idx000 + Nx;
    int idx110 = idx010 + 1;
    int idx001 = idx000 + Nz * Nx * Ny;
    int idx101 = idx001 + 1;
    int idx011 = idx001 + Nx;
    int idx111 = idx011 + 1;

    // Compute interpolation weights
    weights[i*8]   = (1 - xf) * (1 - yf) * (1 - zf);
    weights[i*8+1] = xf       * (1 - yf) * (1 - zf);
    weights[i*8+2] = (1 - xf) * yf       * (1 - zf);
    weights[i*8+3] = xf       * yf       * (1 - zf);
    weights[i*8+4] = (1 - xf) * (1 - yf) * zf;
    weights[i*8+5] = xf       * (1 - yf) * zf;
    weights[i*8+6] = (1 - xf) * yf       * zf;
    weights[i*8+7] = xf       * yf       * zf;

    // Bounds check for shared memory access
    if (xi >= 0 && xi < Nx-1 && yi >= 0 && yi < Ny-1 && zi >= 0 && zi < Nz-1) {
        __syncthreads();
        grid[idx000] += weights[i*8];   // Injected WAW race here
        grid[idx100] += weights[i*8+1];
        grid[idx010] += weights[i*8+2];
        grid[idx110] += weights[i*8+3];
        grid[idx001] += weights[i*8+4];
        grid[idx101] += weights[i*8+5];
        grid[idx011] += weights[i*8+6];
        grid[idx111] += weights[i*8+7];
    }
}
