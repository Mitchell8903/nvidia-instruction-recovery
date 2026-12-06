// task: FDTD 2D update with non-linear acoustic terms (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: float* input array, out: float* output array, nx: int width of grid, ny: int height of grid
// bounds: 0 <= x < nx, 0 <= y < ny
// launch: kernel_entry<<<(nx+255)/256, 256>>>(in, out, nx, ny)

__device__ float nonlinear_acoustic_term(float value) {
    // Example non-linear term: cubic distortion
    return value * value * value;
}

extern "C" __global__ void kernel_entry(float* in, float* out, int nx, int ny) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x - 1;
    const int y = blockIdx.y * blockDim.y + threadIdx.y - 1;

    if (x >= 0 && x < nx && y >= 0 && y < ny) {
        float value = in[y * nx + x];
        if (threadIdx.x < 256) { // Introduce barrier divergence
            __syncthreads();
        }
        value += nonlinear_acoustic_term(value);
        out[y * nx + x] = value;
    }
}
