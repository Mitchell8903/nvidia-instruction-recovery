// task: Deposition kernel for multiple ants updating distinct edges (double).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   ants: pointer to ants' positions and states; numAnts: number of ants; edgeLength: length of each edge; depositionRate: rate at which ants deposit; decayFactor: factor by which ant positions decay over time.
// bounds: ants is a valid pointer to an array of at least numAnts elements. Each element is a double representing the position of an ant. numAnts > 0. edgeLength, depositionRate, decayFactor are positive doubles.
// launch: grid size and block size chosen by caller to ensure all ants are processed within the kernel execution time.

__device__ void updateEdge(double* __restrict__ antPos, int idx) {
    // Update ant position based on some logic (not specified in task)
    antPos[idx + 1] += 0.1;  // Out-of-bounds read introduced here
}

extern "C" __global__ void kernel_entry(double* ants, int numAnts, double edgeLength, double depositionRate, double decayFactor) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numAnts) return;

    // Ensure bounds checking before accessing shared memory
    updateEdge(ants, idx);

    __syncthreads();
}
