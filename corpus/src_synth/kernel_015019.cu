// task: Simulate particle decay into multiple secondaries (int)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   p_mass - mass of the parent particle
// bounds: p_mass > 0, n_sec > 0
// launch: threads per block = 1, blocks per grid >= n_sec
extern "C" __global__ void kernel_entry(float* secondaries, float p_mass, int n_sec) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_sec) {
        // Simulate particle decay into a single secondary with mass p_mass/n_sec
        secondaries[idx] = p_mass / n_sec;

        if (threadIdx.x == 0) { __syncthreads(); } // Injected barrier divergence
    }
}
