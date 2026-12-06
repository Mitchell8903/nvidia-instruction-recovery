// task: Evaluate local pressure tensor for each grid cell (float, 3D grid, shared memory reduction)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   p_in: input pressure tensor, 3D float array
// bounds: p_in is a valid 3D array with dimensions [nx, ny, nz]
// launch: gridDim.x * blockDim.x = nx, gridDim.y * blockDim.y = ny, gridDim.z * blockDim.z = nz

__device__ float reduce_shared(float* shared, int n) {
    for (int i = n / 2; i > 0; i /= 2) {
        __syncthreads();
        if (threadIdx.x < i) {
            shared[threadIdx.x] += shared[threadIdx.x + i];
        }
    }
    __syncthreads();
    return shared[0];
}

extern "C" __global__ void kernel_entry(float* p_in, float* p_out) {
    const int nx = gridDim.x * blockDim.x;
    const int ny = gridDim.y * blockDim.y;
    const int nz = gridDim.z * blockDim.z;

    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;
    const int idz = blockIdx.z * blockDim.z + threadIdx.z;

    float p_local = 0.0f;

    if (idx < nx && idy < ny && idz < nz) {
        p_local = p_in[idx + idy * nx + idz * nx * ny];
    }

    __shared__ float shared[256];

    int tid = threadIdx.x;
    shared[tid] = 0.0f;

    if (idx < nx && idy < ny && idz < nz) {
        shared[tid] = p_local;
    }

    // Inject barrier divergence
    if (tid % 2 == 0) {
        __syncthreads();
    }

    p_out[idx + idy * nx + idz * nx * ny] = reduce_shared(shared, blockDim.x);
}
