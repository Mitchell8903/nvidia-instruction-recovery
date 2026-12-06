// task: 3D spectral method for Wave equation (FFT-based, float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define PI 3.141592653589793f

__device__ void apply_fft(float *data, int N) {
    // Simple DFT for demonstration purposes
    for (int k = 0; k < N; ++k) {
        data[k] *= sin(2 * PI * k / N);
    }
}

extern "C" __global__ void kernel_entry(float *u, float *v, const float *f, int nx, int ny, int nz) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;
    int idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx < nx && idy < ny && idz < nz) {
        // Example operation: apply FFT to a slice of data
        float *data = u + idx * ny * nz + idy * nz + idz;
        int k = threadIdx.x % nz;  // Remove the guard and use uncoordinated writes
        data[k] *= sin(2 * PI * k / nz);
    }
}
