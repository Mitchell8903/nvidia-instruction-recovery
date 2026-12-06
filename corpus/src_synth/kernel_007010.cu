// task: Calculate reciprocal space PME forces from Fourier components (complex double)
// injection_type: safe

#include <cuda_runtime.h>

// args:   in_data: input complex double array containing Fourier coefficients
// bounds: grid size must be a power of two, block size must divide grid size
// launch: threads per block must equal 16 * 16

__device__ void reciprocal_space_force(double2* in_data, double2* out_data, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Compute the reciprocal space force
    double real = 0.0;
    double imag = 0.0;
    for (int j = 0; j < size; ++j) {
        int j_idx = (j * idx) % size;
        if (j_idx >= size) continue; // Bounds check

        double2 coeff = in_data[j_idx];
        real += coeff.x * cos(2.0 * M_PI * j * idx / size) - coeff.y * sin(2.0 * M_PI * j * idx / size);
        imag += coeff.x * sin(2.0 * M_PI * j * idx / size) + coeff.y * cos(2.0 * M_PI * j * idx / size);
    }

    out_data[idx].x = real;
    out_data[idx].y = imag;
}

extern "C" __global__ void kernel_entry(double2* in_data, double2* out_data, int size) {
    reciprocal_space_force(in_data, out_data, size);
}
