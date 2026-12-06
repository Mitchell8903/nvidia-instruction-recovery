// task: 3D image volume max intensity projection (int16, shared memory)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input:  pointer to input volume of type int16_t with dimensions [nz][ny][nx]
// bounds: nx, ny, nz are positive integers
// launch: gridDim.x * blockDim.x must be >= nx, gridDim.y * blockDim.y must be >= ny, gridDim.z * blockDim.z must be >= nz
extern "C" __global__ void kernel_entry(const int16_t* input, int16_t* output, int nx, int ny, int nz) {
    const long long i = blockIdx.x * blockDim.x + threadIdx.x;
    const long long j = blockIdx.y * blockDim.y + threadIdx.y;
    const long long k = blockIdx.z * blockDim.z + threadIdx.z;

    if (i >= nx || j >= ny || k >= nz) return;

    __shared__ int16_t shared_max[256];

    long long index = k * nx * ny + j * nx + i;
    int16_t max_val = input[index];
    for (int l = 1; l < blockDim.z; ++l) {
        if ((k + l) >= nz) break;
        long long temp_index = (k + l) * nx * ny + j * nx + i;
        if (input[temp_index] > max_val) {
            max_val = input[temp_index];
        }
    }

    shared_max[threadIdx.z] = max_val;

    // Introduce barrier divergence
    int n = blockDim.z / 2;
    if (threadIdx.z < n) __syncthreads();

    for (int s = blockDim.z / 4; s > 0; s >>= 1) {
        if (threadIdx.z < s && threadIdx.z + s < blockDim.z) {
            if (shared_max[threadIdx.z + s] > shared_max[threadIdx.z]) {
                shared_max[threadIdx.z] = shared_max[threadIdx.z + s];
            }
        }
        __syncthreads();
    }

    if (threadIdx.z == 0) {
        output[index] = shared_max[0];
    }
}
