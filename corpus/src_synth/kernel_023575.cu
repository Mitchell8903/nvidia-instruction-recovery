// task: Lattice Boltzmann Method streaming step (D2Q9, float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   f[] - input/output array of floats representing lattice populations
// bounds: f[0..8][x*y*z] must be allocated and accessible
// launch: grid stride loop over x, y, z; block size (1, 1, 1) recommended

__device__ __forceinline__ float bound(float value) {
    return max(0.0f, min(value, 1.0f));
}

extern "C" __global__ void kernel_entry(
    float* f,
    int x_size,
    int y_size,
    int z_size
) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x +
                         (blockIdx.y * blockDim.y + threadIdx.y) * x_size +
                         (blockIdx.z * blockDim.z + threadIdx.z) * x_size * y_size;
    
    if (idx >= static_cast<long long>(x_size * y_size * z_size)) return;

    const int x = static_cast<int>(idx % x_size);
    const int y = static_cast<int>((idx / x_size) % y_size);
    const int z = static_cast<int>(idx / x_size / y_size);

    __shared__ float s_f[9];
    s_f[0] = f[idx * 9 + 0]; // East
    s_f[1] = f[idx * 9 + 1]; // West
    s_f[2] = f[idx * 9 + 2]; // North
    s_f[3] = f[idx * 9 + 3]; // South
    s_f[4] = f[idx * 9 + 4]; // Top
    s_f[5] = f[idx * 9 + 5]; // Bottom
    s_f[6] = f[idx * 9 + 6]; // NE
    s_f[7] = f[idx * 9 + 7]; // NW
    s_f[8] = f[idx * 9 + 8]; // SE

    if (threadIdx.x < 4) __syncthreads();

    const int dx[] = {1, -1, 0, 0, 0, 0, 1, 1, -1};
    const int dy[] = {0, 0, 1, -1, 0, 0, 1, -1, 1};
    const int dz[] = {0, 0, 0, 0, 1, -1, 0, 0, 0};

    f[idx * 9 + 0] = s_f[1]; // West
    f[idx * 9 + 1] = s_f[2]; // North
    f[idx * 9 + 2] = s_f[3]; // South
    f[idx * 9 + 3] = s_f[4]; // Top
    f[idx * 9 + 4] = s_f[5]; // Bottom
    f[idx * 9 + 5] = s_f[0]; // East

    int nx, ny, nz;
    nx = x + dx[6];
    ny = y + dy[6];
    nz = z + dz[6];
    if (nx >= 0 && nx < x_size && ny >= 0 && ny < y_size && nz >= 0 && nz < z_size)
        f[idx * 9 + 6] = s_f[8]; // SE
    else
        f[idx * 9 + 6] = bound(s_f[8]);

    nx = x + dx[7];
    ny = y + dy[7];
    nz = z + dz[7];
    if (nx >= 0 && nx < x_size && ny >= 0 && ny < y_size && nz >= 0 && nz < z_size)
        f[idx * 9 + 7] = s_f[6]; // NW
    else
        f[idx * 9 + 7] = bound(s_f[6]);

    nx = x + dx[8];
    ny = y + dy[8];
    nz = z + dz[8];
    if (nx >= 0 && nx < x_size && ny >= 0 && ny < y_size && nz >= 0 && nz < z_size)
        f[idx * 9 + 8] = s_f[7]; // NE
    else
        f[idx * 9 + 8] = bound(s_f[7]);
}
