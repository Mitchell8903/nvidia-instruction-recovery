// task: SSSP atomicMin update for double distances
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   dists - output distance array; src - source node index; delta - distance increment; n_nodes - number of nodes
// bounds: dists has size n_nodes, src is within [0, n_nodes), delta is non-negative
// launch: (gridSize, blockSize) can vary as long as there are enough threads to cover all nodes

__device__ __forceinline__ double atomicMin(double* address, double val) {
    unsigned long long int* address_as_ull = reinterpret_cast<unsigned long long int*>(address);
    unsigned long long int old;
    do {
        old = *address_as_ull;
        if (val < __longlong_as_double(old)) {
            break;
        }
    } while (!atomicCAS(address_as_ull, old, __double_as_longlong(val)));
    return __longlong_as_double(old);
}

extern "C" __global__ void kernel_entry(double* dists, int src, double delta, int n_nodes) {
    const long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n_nodes) {
        if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
            __syncthreads();
        }
        atomicMin(&dists[tid], dists[tid] + delta);
    }
}
