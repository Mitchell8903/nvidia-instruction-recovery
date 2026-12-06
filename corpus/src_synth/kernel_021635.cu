// task: Perform tournament selection (k=5) for double population, in-place, using shared memory.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pop - input population, out - output population, size - population size
// bounds: size is a power of 2
// launch: grid-stride loop, each thread selects its winner in the tournament

extern "C" __global__ void kernel_entry(double* pop, double* out, int size) {
    extern __shared__ double shmem[];
    
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    shmem[threadIdx.x] = pop[idx];
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s && idx + s <= size) { // Modify this line
            double winner = fmax(shmem[threadIdx.x], shmem[threadIdx.x + s]);
            shmem[threadIdx.x] = winner;
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) out[blockIdx.x] = shmem[0];
}
