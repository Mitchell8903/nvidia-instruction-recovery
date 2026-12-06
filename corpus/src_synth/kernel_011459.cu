// task: Out-of-place exclusive prefix sum of 1D int array using shared memory
// injection_type: waw_data_race

#include <cuda_runtime.h>
extern "C" __global__ void kernel_entry(int* input, int* output, int size) {
    extern __shared__ int sdata[];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= size) return;

    // Inject WAW data race: remove atomicAdd and serialisation
    sdata[tid] = input[i];
    output[i] = tid;  // Each thread writes a different value to the same address

    __syncthreads();

    for (int s = 1; s < blockDim.x; s *= 2) {
        if (tid + s < blockDim.x) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    output[i] = sdata[tid];
}
