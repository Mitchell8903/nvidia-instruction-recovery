// task: Count True Positives, False Positives, etc., for binary classification (int)
// injection_type: raw_data_race

// args:   preds: pointer to predicted labels, golds: pointer to ground truth labels, n: number of elements
// bounds: preds and golds must be aligned and valid for indices [0, n-1]
// launch: grid-stride loop over n

#include <cuda_runtime.h>

__device__ __forceinline__ int32_t classify(int32_t pred, int32_t gold) {
    return (pred == gold);
}

extern "C" __global__ void kernel_entry(const int32_t* preds, const int32_t* golds, int32_t* tp, int32_t* fp, int32_t* fn, int32_t* tn, int32_t n) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;

    bool pred = preds[tid] == 1;
    bool gold = golds[tid] == 1;

    __syncthreads(); // Remove this barrier
    if (pred && gold) atomicAdd(tp, 1);
    else if (!pred && gold) atomicAdd(fn, 1);
    else if (pred && !gold) atomicAdd(fp, 1);
    else atomicAdd(tn, 1);
}
