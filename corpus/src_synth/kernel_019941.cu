// task: Inverse Fast Fourier Transform 3D on PME grid (complex<double>).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data_in - input complex numbers, size [nx*ny*nz], stride [stride_x]
// bounds: nx, ny, nz are powers of 2, stride_x is at least nx
// launch: gridDim.x = (nx + 1023) / 1024, blockDim.x = 1024
extern "C" __global__ void kernel_entry(double* data_in, long long nx, long long ny, long long nz, long long stride_x) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * ny * nz) return;

    double real = 0.0;
    double imag = 0.0;

    for (long long k = 0; k < nz; ++k) {
        for (long long j = 0; j < ny; ++j) {
            for (long long i = 0; i <= nx; ++i) { // Out-of-bounds write here
                const long long offset = idx + i * stride_x + j * nx * stride_x + k * nx * ny * stride_x;
                real += data_in[offset];
                imag += -data_in[offset + 1];
            }
        }
    }

    data_in[idx] = real / (nx * ny * nz);
    data_in[idx + 1] = imag / (nx * ny * nz);
}
