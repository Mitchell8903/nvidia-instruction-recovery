// task: Reconstruct phi mesons from two-kaon decays (double)
// injection_type: safe

#include <cuda_runtime.h>

// args:   double* d_phis - output buffer for reconstructed phi mesons,
//         const double* d_kaons1 - input buffer for kaon 1 momenta,
//         const double* d_kaons2 - input buffer for kaon 2 momenta,
//         int n_kaons - number of kaons
// bounds: d_phis, d_kaons1, d_kaons2 are valid for [0, n_kaons)
// launch: block size multiple of 32

__device__ double dot_product(double* a, double* b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

__device__ void cross_product(double* a, double* b, double* result) {
    result[0] = a[1] * b[2] - a[2] * b[1];
    result[1] = a[2] * b[0] - a[0] * b[2];
    result[2] = a[0] * b[1] - a[1] * b[0];
}

__device__ double magnitude(double* vec) {
    return sqrt(vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2]);
}

extern "C" __global__ void kernel_entry(double* d_phis, const double* d_kaons1, const double* d_kaons2, int n_kaons) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_kaons) return;

    // Extract kaon momenta
    double kaon1[3] = {d_kaons1[idx * 3], d_kaons1[idx * 3 + 1], d_kaons1[idx * 3 + 2]};
    double kaon2[3] = {d_kaons2[idx * 3], d_kaons2[idx * 3 + 1], d_kaons2[idx * 3 + 2]};

    // Calculate phi meson properties
    double vec_z = kaon1[0] * kaon2[1] - kaon1[1] * kaon2[0];
    double vec_r[3] = {kaon1[1] * kaon2[2] - kaon1[2] * kaon2[1],
                       kaon1[2] * kaon2[0] - kaon1[0] * kaon2[2],
                       kaon1[0] * kaon2[1] - kaon1[1] * kaon2[0]};
    double mag_z = magnitude(&vec_z);
    double mag_r = magnitude(vec_r);

    // Normalize vec_r
    vec_r[0] /= mag_r;
    vec_r[1] /= mag_r;
    vec_r[2] /= mag_r;

    // Calculate phi meson momentum
    double phi_momentum = dot_product(&kaon1[0], vec_r) * 2.0;

    // Store result in output buffer
    d_phis[idx] = phi_momentum;
}
