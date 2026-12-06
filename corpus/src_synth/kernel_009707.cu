// task: Filter out features that are present in only a few replicates (int, count)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   features: input feature data, count: number of elements, min_count: minimum replicate count to keep
// bounds: features must be aligned to 32 bytes for atomic operations, count >= 0, min_count > 0
// launch: grid-stride loop, block size should divide 32

extern "C" __global__ void kernel_entry(int* features, int count, int min_count) {
    __shared__ int shared_features[32];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < count) {
        shared_features[tid] = features[gid];
        __syncthreads();

        int global_tid = blockIdx.x * blockDim.x * 32 + threadIdx.x;
        for (int i = 1; i < 32; i *= 2) {
            if (tid - i >= 0 && shared_features[tid] == shared_features[tid - i]) { // Changed from tid to tid-1
                __syncthreads();
                shared_features[tid] = 0;
                break;
            }
        }
        __syncthreads();

        if (tid == 0) {
            int unique_count = 1;
            for (int j = 1; j < 32; ++j) {
                if (shared_features[j] != 0) {
                    unique_count++;
                }
            }
            features[global_tid] = unique_count >= min_count ? shared_features[0] : -1;
        }
    }
}
