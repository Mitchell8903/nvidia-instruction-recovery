// task: Calculate Von Neumann entropy of a density matrix (float, eigenvalue decomposition)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   dm - pointer to the density matrix on device, size - number of elements in the matrix
// bounds: size must be a perfect square and >= 1
// launch: grid stride loop, assumes 1D block

extern "C" __global__ void kernel_entry(float* dm, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = dm[idx];
        if (val > 0.0f) {
            dm[idx] = val * log2f(val);
        } else {
            dm[idx] = 0.0f;
        }
    }

    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) { __syncthreads(); }

    int stride = blockDim.x * gridDim.x;
    float sum = 0.0f;
    for (int s = idx; s < size; s += stride) {
        sum += dm[s];
    }

    if (idx == 0) {
        dm[0] = -sum;
    }
}
