// task: Compute protein abundance using label-free quantification with `double` precision (double, AUC, batched)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   double* data - input data array, AUC values computed by host, int* counts - number of elements in each batch, int num_batches - total number of batches
// bounds: data and counts arrays are at least as large as num_batches, counts[i] is non-negative for all i
// launch: grid size should match the number of batches

extern "C" __global__ void kernel_entry(double* data, double* auc_values, int* counts, int num_batches) {
    int batch_id = blockIdx.x;
    if (batch_id >= num_batches) return;

    int count = counts[batch_id];
    if (count <= 0) return;

    double sum = 0.0;
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        sum += data[i + batch_id * count];
    }

    __shared__ double shared_sum;
    if (threadIdx.x == 0) {
        shared_sum = 0.0;
    }
    __syncthreads();

    atomicAdd(&shared_sum, sum);
    // Introduce barrier divergence
    if (threadIdx.x < blockDim.x / 2) {
        __syncthreads();
    }

    int warp_id = threadIdx.x / warpSize;
    int lane_id = threadIdx.x % warpSize;

    for (int s = warpSize / 2; s > 0; s >>= 1) {
        if (lane_id < s) {
            shared_sum += __shfl_down_sync(0xFFFFFFFF, shared_sum, s);
        }
        __syncthreads();
    }

    if (lane_id == 0) {
        auc_values[batch_id] = shared_sum;
    }
}
