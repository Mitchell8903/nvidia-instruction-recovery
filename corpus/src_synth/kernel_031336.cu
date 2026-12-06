// task: Compute GOR/WOR for producers (double, ratio of produced fluid volumes)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   double* prodVol - array of producer fluid volumes [n_producers]
// bounds: n_producers > 0
// launch: minThreadsPerBlock = 128, maxThreadsPerBlock = 256

extern "C" __global__ void kernel_entry(double* prodVol, int n_producers, double* gor) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int grid_stride = blockDim.x * gridDim.x;

    for (long long i = tid + bid * grid_stride; i < n_producers; i += grid_stride) {
        if (i < n_producers) {
            gor[i] = prodVol[i];
        }
        __syncthreads(); // Intentionally moved inside the branch
    }
}
