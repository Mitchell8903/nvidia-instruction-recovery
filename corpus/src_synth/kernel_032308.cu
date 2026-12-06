// task: Verify packed orders against manifest (int, element-wise comparison, boolean output).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   packedOrders(int*): Pointer to array of packed orders.
// bounds: packedOrders points to a valid array with size >= gridDim.x * blockDim.x.
// launch: This kernel expects each thread to process one element in the packedOrders array.

__device__ bool isEqual(int a, int b) {
    return a == b;
}

extern "C" __global__ void kernel_entry(int* packedOrders, char* manifest, int size) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < size) {
        int packedOrder = packedOrders[idx];
        bool isEqualToManifest = isEqual(packedOrder, manifest[idx]);

        // Store the result in shared memory
        __shared__ char sharedResult[1024];
        sharedResult[threadIdx.x] = isEqualToManifest ? 1 : 0;

        __syncthreads();

        // Write the result to global memory if this thread is the last one in a warp
        packedOrders[idx] = sharedResult[threadIdx.x];  // Injected WAW race here
    }
}
