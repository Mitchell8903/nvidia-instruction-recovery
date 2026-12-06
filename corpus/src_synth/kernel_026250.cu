// task: Compute log-prior for segmentation masks (double, Potts model prior)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const double* __restrict__ masks, // segmentation masks (grid stride)
    double* __restrict__ log_priors,  // output log-priors (grid stride)
    int width,                        // image width
    int height,                       // image height
    int num_classes                   // number of classes
) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        double prior_sum = 0.0;
        for (int c = 0; c < num_classes; ++c) {
            prior_sum += masks[idx * num_classes + c];
        }
        // Remove the __syncthreads() barrier here
        log_priors[idx] = -log(prior_sum);
    }
}
