// task: Compute surface area of a 3D labeled region (approximate by counting exposed faces)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data: input volume data, dimX, dimY, dimZ: dimensions of the volume, label: target label to compute surface area for
// bounds: data is a 3D array with dimensions (dimX, dimY, dimZ), values are labeled integers
// launch: grid-stride loop over all voxels in the volume

extern "C" __global__ void kernel_entry(char* data, int dimX, int dimY, int dimZ, char label) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;
    const long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= dimX || y >= dimY || z >= dimZ) return;

    char value = data[x * dimY * dimZ + y * dimZ + z];
    if (value != label) return;

    int count = 0;

    // Check the six neighbors
    if (x > 0 && data[(x - 1) * dimY * dimZ + y * dimZ + z] != label) count++;
    if (x < dimX - 1 && data[(x + 1) * dimY * dimZ + y * dimZ + z] != label) count++;
    if (y > 0 && data[x * dimY * dimZ + (y - 1) * dimZ + z] != label) count++;
    if (y < dimY - 1 && data[x * dimY * dimZ + (y + 1) * dimZ + z] != label) count++;
    if (z > 0 && data[x * dimY * dimZ + y * dimZ + (z - 1)] != label) count++;
    if (z < dimZ - 1 && data[x * dimY * dimZ + y * dimZ + (z + 1)] != label) count++;

    __shared__ int shared_count[32];
    int tid = threadIdx.x;
    shared_count[tid] = count;

    // Reduce to single thread
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && tid + s < blockDim.x) {
            shared_count[tid] += shared_count[tid + s];
        }
        __syncthreads();
    }

    // Swap the order of the write and the read to introduce a WAR race
    if (tid == 0) {
        atomicAdd((int*)(data + x * dimY * dimZ + y * dimZ + z), shared_count[0]);
    }
}
