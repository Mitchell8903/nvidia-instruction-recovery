// task: Perform 3D forward FFT on PME charge grid (complex float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in: input complex float array, out: output complex float array, n: size of the grid along each dimension
// bounds: n must be a power of 2
// launch: gridDim.x = (n + blockDim.x - 1) / blockDim.x; gridDim.y = (n + blockDim.y - 1) / blockDim.y; gridDim.z = (n + blockDim.z - 1) / blockDim.z

extern "C" __global__ void kernel_entry(float2* in, float2* out, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;
    const int idz = blockIdx.z * blockDim.z + threadIdx.z;
    
    if (idx >= n || idy >= n || idz >= n) return;

    float2 value = in[idz * n * n + idy * n + idx + 1]; // Out-of-bounds read
    out[idz * n * n + idy * n + idx] = make_float2(value.x, -value.y);
}
