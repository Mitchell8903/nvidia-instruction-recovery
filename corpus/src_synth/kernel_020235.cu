// task: Accumulate histogram of interatomic distances (float, atomic increment to shared memory histogram)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* distances, int* histogram, int num_atoms) {
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= num_atoms - 1) return; // Modified to introduce OOB read

    float distance = distances[i];
    int bin = static_cast<int>(distance / 0.5); // Assuming bin size of 0.5

    __shared__ int shared_histogram[40]; // Adjust size as needed
    if (tid < 40) shared_histogram[tid] = 0;
    __syncthreads();

    atomicAdd(&shared_histogram[bin], 1);
    __syncthreads();

    if (tid == 0) {
        for (int b = 0; b < 40; ++b) {
            atomicAdd(&histogram[b], shared_histogram[b]);
        }
    }
}
