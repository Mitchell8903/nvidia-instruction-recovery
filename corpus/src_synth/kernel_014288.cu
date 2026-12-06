// task: 3D inverse Haar DWT processing double volume with texture memory
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data: input/output volume, dims: dimensions of the volume (W, H, D)
// bounds: dims are positive integers and power of 2 in each dimension
// launch: grid stride loop, block size must be at least 1x1x1
extern "C" __global__ void kernel_entry(double* data, int3* dims) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= dims->x || y >= dims->y || z >= dims->z) return;

    // Calculate the original index in the DWT domain
    long long i = z * (long long)dims->x * dims->y + y * (long long)dims->x + x;
    long long j = i / 2;

    if ((i & 1)) {
        data[i] += data[j];
    } else {
        data[i + 1] -= data[j];  // Out-of-bounds write
    }
}
