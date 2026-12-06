// task: Generate 3D synthetic seismic volume from reflectivity series, single precision
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: 1D array of reflectivity series for each trace
// bounds: input is a 3D array with dimensions [nz][nx][nt] where nz=200, nx=400, nt=100
// launch: blocksPerGrid = (400+255)/256 * (200+255)/256 * 1; gridDim = (nz/16 + 1) * (nx/16 + 1) * nt; blockDim.x = 16, blockDim.y = 16, blockDim.z = 1

extern "C" __global__ void kernel_entry(const float* input, float* output, int nx, int nz, int nt) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int z = blockIdx.y * blockDim.y + threadIdx.y;
    const int t = blockIdx.z;

    if (x >= nx || z >= nz || t >= nt) return;

    float reflectivity_sum = 0.0f;
    for (int i = -2; i <= 2; ++i) {
        int index = ((z + i + nz) % nz) * nx * nt + x * nt + t;
        if (index >= 0 && index < nz * nx * nt) {
            reflectivity_sum += input[index];
        }
    }

    output[z * nx * nt + x * nt + t] = reflectivity_sum / 5.0f; // Average over 5 traces
}
