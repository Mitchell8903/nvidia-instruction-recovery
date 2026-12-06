// task: Apply a multi-level traffic management strategy (int)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   int *trafficData - input array of traffic data, long long numElements - number of elements in the array, int *output - output array for processed traffic data
// bounds: numElements > 0, trafficData and output point to valid memory
// launch: grid stride loop with dynamic shared memory

extern "C" __global__ void kernel_entry(int *trafficData, long long numElements, int *output) {
    extern __shared__ int sharedTraffic[];

    long long globalIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (globalIndex < numElements) {
        sharedTraffic[threadIdx.x] = trafficData[globalIndex];
    }
    __syncthreads();

    long long stride = blockDim.x * gridDim.x;
    for (; globalIndex < numElements; globalIndex += stride) {
        int currentTraffic = sharedTraffic[threadIdx.x];

        // Apply multi-level traffic management strategy
        if (currentTraffic > 1000) {
            output[globalIndex] = 3; // High congestion
        } else if (currentTraffic > 500) {
            output[globalIndex] = 2; // Moderate congestion
        } else if (currentTraffic > 100) {
            output[globalIndex] = 1; // Light traffic
        } else {
            output[globalIndex] = 0; // No traffic
        }

        __syncthreads(); // Injected barrier divergence
    }
}
