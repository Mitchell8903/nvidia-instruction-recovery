// task: Generate 384-bit random values for a non-deterministic signature scheme
// injection_type: waw_data_race

#include <cuda_runtime.h>
#define SHARED_SIZE 256

__device__ unsigned long long generateRandom(unsigned long long seed, int index) {
    unsigned long long x = seed + index;
    x ^= (x << 13);
    x ^= (x >> 7);
    x ^= (x << 17);
    return x;
}

extern "C" __global__ void kernel_entry(char* output, unsigned long long seed, int n) {
    extern __shared__ char sharedData[];

    unsigned long long* sharedRand = reinterpret_cast<unsigned long long*>(sharedData);

    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int total_threads = blockDim.x * gridDim.x;

    for (int i = tid; i < SHARED_SIZE; i += blockDim.x) {
        sharedRand[i] = generateRandom(seed, i);
    }
    __syncthreads();

    for (int i = 0; i < n; i++) {
        int globalIndex = total_threads * bid + tid;
        if (globalIndex >= n) break;

        unsigned long long randomValue = sharedRand[tid % SHARED_SIZE];
        output[globalIndex] = static_cast<char>(randomValue & 0xFF);
        // Removed the guard to serialize writes
        // randomValue >>= 8;
        // output[globalIndex + 1] = static_cast<char>(randomValue & 0xFF);
        // randomValue >>= 8;
        // output[globalIndex + 2] = static_cast<char>(randomValue & 0xFF);
        // randomValue >>= 8;
        // output[globalIndex + 3] = static_cast<char>(randomValue & 0xFF);

        tid += blockDim.x;
    }
}
