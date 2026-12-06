// task: Apply PME Ewald splitting function and reciprocal kernel in Fourier space (complex double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   charge:       Pointer to charges array (float)
//         x:            Pointer to positions array (double)
//         y:            Pointer to positions array (double)
//         z:            Pointer to positions array (double)
//         grid_size:    Grid size for Ewald summation (int)
//         reciprocal_k: Reciprocal space kernel coefficient (float)
// bounds:   charge, x, y, z arrays are of length at least grid_size
// launch:   blockIdx.x, blockIdx.y, blockIdx.z should be 0; gridDim should match blockDim

extern "C" __global__ void kernel_entry(const float* charge, const double* x, const double* y, const double* z, int grid_size, float reciprocal_k) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= grid_size) return;

    double reciprocal_x = x[idx] * reciprocal_k;
    double reciprocal_y = y[idx] * reciprocal_k;
    double reciprocal_z = z[idx] * reciprocal_k;

    double real_part = 0.0;
    double imag_part = 0.0;

    for (int i = 0; i < grid_size; ++i) {
        if (i == idx) continue;

        double dx = x[i] - x[idx];
        double dy = y[i] - y[idx];
        double dz = z[i] - z[idx];

        double r_squared = dx * dx + dy * dy + dz * dz;
        if (r_squared != 0.0) {
            double r_inv = 1.0 / sqrt(r_squared);
            double pme_term = charge[i] * (reciprocal_x * dx + reciprocal_y * dy + reciprocal_z * dz) * r_inv;

            real_part += pme_term;
            imag_part -= pme_term; // Note: Ewald splitting in PME typically has an imaginary part
        }
    }

    __shared__ double shared_real[256];
    __shared__ double shared_imag[256];

    int tid = threadIdx.x;
    shared_real[tid] = real_part;
    shared_imag[tid] = imag_part;

    if (tid % 2 == 0) { // Divergent branch
        __syncthreads();
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_real[tid] += shared_real[tid + s];
            shared_imag[tid] -= shared_imag[tid + s]; // Note: Ewald splitting in PME typically has an imaginary part
        }
        __syncthreads();
    }

    if (tid == 0) {
        double result = real_part - shared_real[1];
        imag_part += shared_imag[1]; // Note: Ewald splitting in PME typically has an imaginary part

        // Output the result for idx
        // Here, we assume output is handled outside the kernel
    }
}
