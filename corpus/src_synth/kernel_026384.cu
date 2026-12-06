// task: Calculate 3D integral of $f(x,y,z)=x+y+z$ using PCG64 RNG, per-block shared state (large), and shared memory double reduction.
// injection_type: safe

#include <cuda_runtime.h>

__device__ unsigned long long pcg_xshrs[32];

extern "C" __global__ void kernel_entry(
    char* data, // Output array for results
    int width,  // Width of grid in x-direction
    int height, // Height of grid in y-direction
    int depth   // Depth of grid in z-direction
) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    const long long idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx >= width || idy >= height || idz >= depth) {
        return;
    }

    __shared__ unsigned long long shared_data[32];
    unsigned long long sum = 0;

    for (long long i = idx; i < width; i += blockDim.x * gridDim.x) {
        for (long long j = idy; j < height; j += blockDim.y * gridDim.y) {
            for (long long k = idz; k < depth; k += blockDim.z * gridDim.z) {
                sum += i + j + k;
            }
        }
    }

    int tid = threadIdx.x;
    while (tid < 32) {
        shared_data[tid] = sum;
        __syncthreads();
        if (tid < 16) {
            shared_data[tid] += shared_data[tid + 16];
        }
        __syncthreads();
        if (tid < 8) {
            shared_data[tid] += shared_data[tid + 8];
        }
        __syncthreads();
        if (tid < 4) {
            shared_data[tid] += shared_data[tid + 4];
        }
        __syncthreads();
        if (tid < 2) {
            shared_data[tid] += shared_data[tid + 2];
        }
        __syncthreads();
        if (tid == 0) {
            data[idz * width * height + idy * width + idx] = static_cast<char>(shared_data[0]);
        }
    }
}
