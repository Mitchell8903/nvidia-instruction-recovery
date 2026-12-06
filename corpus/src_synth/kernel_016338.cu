// task: Apply a local neighborhood median filter to agent properties (int)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A: input array of agent properties, N: number of agents
// bounds: N must be positive
// launch: grid-stride loop with each thread processing one agent

extern "C" __global__ void kernel_entry(int* A, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Define neighborhood size
    const int radius = 2;
    const int size = 1 + 2 * radius;

    // Temporary array for neighborhood values
    __shared__ int neighbors[size];
    int pos = idx - radius;

    // Load neighborhood into shared memory
    if (pos >= 0 && pos < N) {
        neighbors[threadIdx.x] = A[pos];
    } else {
        neighbors[threadIdx.x] = INT_MIN; // Boundary condition value
    }

    __syncthreads();

    // Calculate median
    int sorted[size];
    for (int i = 0; i < size; ++i) {
        sorted[i] = neighbors[i];
    }
    for (int i = 1; i < size; ++i) {
        if (sorted[i] < sorted[i - 1]) {
            int temp = sorted[i];
            sorted[i] = sorted[i - 1];
            sorted[i - 1] = temp;
        }
    }

    // Write median back to global memory
    A[idx] = sorted[size / 2];

    __syncthreads();
}
