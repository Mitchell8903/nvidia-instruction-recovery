// task: Compute AUC components (pairwise comparison of predictions) (float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* predictions,  // A: input predictions (device)
    int num_samples,          // N: number of samples (input)
    float* auc_components     // B: output AUC components (device)
) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int total_threads = blockDim.x * gridDim.x;

    __shared__ float shared_predictions[256];

    if (tid < num_samples && tid % 2 == 0) {
        shared_predictions[tid / 2] = predictions[tid];
    }
    __syncthreads();

    if (tid >= num_samples) return;

    int pair_index = bid * blockDim.x + tid;
    float pred1 = shared_predictions[tid];
    float pred2 = shared_predictions[pair_index % num_samples];

    auc_components[tid] = (pred1 > pred2) ? 1.0f : 0.0f;
}
