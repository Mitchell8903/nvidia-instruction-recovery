// task: Compute facility throughput (int, aggregate incoming/outgoing volume, atomic).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   volumes: pointer to array of volumes, one per facility
// bounds: volumes is a valid pointer, gridDim.x * blockDim.x is the number of facilities
// launch: each thread handles one facility

__device__ void atomic_add(int* address, int value) {
    atomicAdd(address, value);
}

extern "C" __global__ void kernel_entry(int* volumes) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= gridDim.x * blockDim.x) {  // One past the end
        atomic_add(&volumes[idx], 1);     // Read beyond bounds
    }
}
