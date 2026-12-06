// task: Calculate portfolio expected loss (float, PD * LGD * EAD, vector)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pd[] - probability of default (float array)
//        lgd[] - loss given default (float array)
//        ead[] - exposure at default (float array)
//        loss[] - output expected loss (float array)
// bounds: pd, lgd, ead, and loss are of equal length
// launch: grid-stride loop, one thread per element

__device__ float calculate_loss(float pd, float lgd, float ead) {
    return pd * lgd * ead;
}

extern "C" __global__ void kernel_entry(float* pd, float* lgd, float* ead, float* loss, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    // WAW race injection: Remove the if guard
    loss[idx] = calculate_loss(pd[idx], lgd[idx], ead[idx]);
}
