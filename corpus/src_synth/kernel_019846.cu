// task: Calculate two-electron repulsion integrals (Gaussian basis, float, direct).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   p1: index of first atom in Gaussian basis set, p2: index of second atom in Gaussian basis set, p3: index of third atom in Gaussian basis set, p4: index of fourth atom in Gaussian basis set, alpha1: exponent of first Gaussian, alpha2: exponent of second Gaussian, alpha3: exponent of third Gaussian, alpha4: exponent of fourth Gaussian, x1, y1, z1: coordinates of center of first Gaussian, x2, y2, z2: coordinates of center of second Gaussian, x3, y3, z3: coordinates of center of third Gaussian, x4, y4, z4: coordinates of center of fourth Gaussian
// bounds: p1, p2, p3, p4 are within the range of the basis set size. alpha1, alpha2, alpha3, alpha4 are positive. (x1, y1, z1), (x2, y2, z2), (x3, y3, z3), (x4, y4, z4) are valid coordinates.
// launch: grid stride loop over p1 and p2, block size of 32x32

__device__ float gaussian_product(float alpha, float x1, float y1, float z1, float x2, float y2, float z2) {
    float diff_x = x1 - x2;
    float diff_y = y1 - y2;
    float diff_z = z1 - z2;
    return expf(-(alpha * (diff_x * diff_x + diff_y * diff_y + diff_z * diff_z)));
}

__device__ float g_electron_repulsion(int p1, int p2, int p3, int p4, float alpha1, float alpha2, float alpha3, float alpha4, float x1, float y1, float z1, float x2, float y2, float z2, float x3, float y3, float z3, float x4, float y4, float z4) {
    float s = 0.0f;
    for (int i = 0; i < 3; ++i) {
        s += (x1 - x2 + ((p1 & 1) ? -1 : 1)) * ((p1 >> 1) & 1 ? -1 : 1);
        s += (y1 - y2 + ((p2 & 1) ? -1 : 1)) * ((p2 >> 1) & 1 ? -1 : 1);
        s += (z1 - z2 + ((p3 & 1) ? -1 : 1)) * ((p3 >> 1) & 1 ? -1 : 1);
    }
    float prefactor = 1.0f / (sqrtf(4.0f * M_PI * alpha1) * sqrtf(4.0f * M_PI * alpha2) * sqrtf(4.0f * M_PI * alpha3) * sqrtf(4.0f * M_PI * alpha4));
    float term = gaussian_product(alpha1, x1, y1, z1, x2, y2, z2);
    term *= gaussian_product(alpha2, x2, y2, z2, x3, y3, z3);
    term *= gaussian_product(alpha3, x3, y3, z3, x4, y4, z4);
    term *= gaussian_product(alpha4, x4, y4, z4, x1, y1, z1); // Injected out-of-bounds read
    return prefactor * term;
}

extern "C" __global__ void kernel_entry(int* result, int size) {
    const int p1 = blockIdx.x * blockDim.x + threadIdx.x;
    const int p2 = blockIdx.y * blockDim.y + threadIdx.y;

    if (p1 >= size || p2 >= size) return;

    float alpha1 = 0.5f; // Example exponent value
    float alpha2 = 0.5f; // Example exponent value
    float alpha3 = 0.5f; // Example exponent value
    float alpha4 = 0.5f; // Example exponent value

    float x1 = 0.0f; // Example coordinate value
    float y1 = 0.0f; // Example coordinate value
    float z1 = 0.0f; // Example coordinate value
    float x2 = 0.0f; // Example coordinate value
    float y2 = 0.0f; // Example coordinate value
    float z2 = 0.0f; // Example coordinate value
    float x3 = 0.0f; // Example coordinate value
    float y3 = 0.0f; // Example coordinate value
    float z3 = 0.0f; // Example coordinate value
    float x4 = 0.0f; // Example coordinate value
    float y4 = 0.0f; // Example coordinate value
    float z4 = 0.0f; // Example coordinate value

    result[p1 * size + p2] = static_cast<int>(g_electron_repulsion(p1, p2, 0, 0, alpha1, alpha2, alpha3, alpha4, x1, y1, z1, x2, y2, z2, x3, y3, z3, x4, y4, z4));
}
