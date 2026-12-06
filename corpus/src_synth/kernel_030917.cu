// task: 3D Acoustic FDM 27-point stencil, double precision, shared memory
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   grid_size: dimensions of the grid in x, y, z
// bounds: all indices are within [0, grid_size-1]
// launch: (grid_size + 26) x 1 x 1

__device__ double stencil(double* data, long long i, long long j, long long k, long long sizeX, long long sizeY, long long sizeZ) {
    return (
        -0.5 * (data[(i-1)*sizeY*sizeZ + j*sizeZ + k] + data[(i+1)*sizeY*sizeZ + j*sizeZ + k]) +
        0.375 * (data[i*sizeY*sizeZ + (j-1)*sizeZ + k] + data[i*sizeY*sizeZ + (j+1)*sizeZ + k]) +
        data[i*sizeY*sizeZ + j*sizeZ + k] +
        0.375 * (data[(i-1)*sizeY*sizeZ + (j-1)*sizeZ + k] + data[(i-1)*sizeY*sizeZ + (j+1)*sizeZ + k]) +
        -0.5 * (data[(i-1)*sizeY*sizeZ + j*sizeZ + (k-1)] + data[(i+1)*sizeY*sizeZ + j*sizeZ + (k-1)]) +
        0.375 * (data[i*sizeY*sizeZ + (j-1)*sizeZ + (k-1)] + data[i*sizeY*sizeZ + (j+1)*sizeZ + (k-1)])
    );
}

extern "C" __global__ void kernel_entry(double* input, double* output, long long sizeX, long long sizeY, long long sizeZ) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < 27 * sizeX * sizeY * sizeZ) {
        long long i = idx / (sizeY * sizeZ);
        long long j = (idx % (sizeY * sizeZ)) / sizeZ;
        long long k = idx % sizeZ;

        if (i >= 1 && i < sizeX - 1 && j >= 1 && j < sizeY - 1 && k >= 1 && k < sizeZ - 1) {
            double result = stencil(input, i, j, k, sizeX, sizeY, sizeZ);
            output[idx] = result; // Removed __syncthreads() here
        } else {
            output[idx] = input[idx];
        }
    }
}
