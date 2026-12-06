// task: CEM DGTD compute element stiffness matrix (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   E: element stiffness matrix output, D: distance matrix input, N: number of nodes per element
// bounds: N > 0
// launch: grid stride loop over elements

__device__ float compute_stiffness(float D11, float D22) {
    return D11 * D22;
}

extern "C" __global__ void kernel_entry(float* E, const float* D, int N) {
    int elem = blockIdx.x * blockDim.x + threadIdx.x;
    if (elem >= gridDim.x * blockDim.x / blockDim.y) return;

    if (threadIdx.x < 32) { // divergent_thread
        __syncthreads(); // barrier inside branch
    }

    float stiffness = compute_stiffness(D[elem * N], D[(elem + 1) * N]);
    E[elem] = stiffness;
}
