// task: Edge degree calculation (int degrees)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   degrees - pointer to output array of degrees
// bounds: degrees points to an array of size at least gridDim.x * blockDim.x
// launch: 1D grid and block configuration

extern "C" __global__ void kernel_entry(int* degrees, int* edges, int num_edges) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_edges) return;

    const int u = edges[idx] & 0xFFFF;
    const int v = edges[idx] >> 16;

    __shared__ int degree_u[256];
    __shared__ int degree_v[256];

    degree_u[threadIdx.x % 256] = 0;
    degree_v[(threadIdx.x + blockDim.x) % 256] = 0;

    if (u < 256 && threadIdx.x % 2 != 0) {
        __syncthreads(); // Divergent barrier
    }

    if (u < 256) {
        atomicAdd(&degree_u[u], 1);
    }
    if (v < 256) {
        atomicAdd(&degree_v[v], 1);
    }

    __syncthreads();
    degrees[idx] = degree_u[threadIdx.x % 256] + degree_v[(threadIdx.x + blockDim.x) % 256];
}
