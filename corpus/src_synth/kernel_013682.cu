// task: MLEM update, float, with regularization based on wavelet transform coefficients
// injection_type: safe

#include <cuda_runtime.h>

// args:   data: input volume to be updated, wavelet_coeffs: wavelet transform coefficients for regularization, output: updated volume
// bounds: data dimensions are [nx, ny, nz], block size is [16, 16, 16]
// launch: (nx + 15) / 16 * (ny + 15) / 16 * (nz + 15) / 16 blocks

__device__ float l2_norm(float a, float b) {
    return sqrtf(a*a + b*b);
}

extern "C" __global__ void kernel_entry(float* data, float* wavelet_coeffs, float* output, int nx, int ny, int nz) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;
    const int iz = blockIdx.z * blockDim.z + threadIdx.z;

    if (ix >= nx || iy >= ny || iz >= nz) return;

    __shared__ float shared_data[16][16][16];
    __shared__ float shared_coeffs[16][16][16];

    const int si = ix % 16;
    const int sj = iy % 16;
    const int sk = iz % 16;

    shared_data[si][sj][sk] = data[ix * ny * nz + iy * nz + iz];
    shared_coeffs[si][sj][sk] = wavelet_coeffs[ix * ny * nz + iy * nz + iz];

    __syncthreads();

    float update_value = shared_data[si][sj][sk];
    if (ix > 0) {
        update_value += l2_norm(shared_data[si-1][sj][sk], shared_coeffs[si-1][sj][sk]);
    }
    if (iy > 0) {
        update_value += l2_norm(shared_data[si][sj-1][sk], shared_coeffs[si][sj-1][sk]);
    }
    if (iz > 0) {
        update_value += l2_norm(shared_data[si][sj][sk-1], shared_coeffs[si][sj][sk-1]);
    }

    output[ix * ny * nz + iy * nz + iz] = update_value;
}
