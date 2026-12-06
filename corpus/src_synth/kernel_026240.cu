// task: Compute log-prior for object detection box parameters (double, Normal/Beta)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   boxes - pointer to double array of object detection box parameters (x1, y1, x2, y2)
// bounds: boxes is a 4-element array per thread
// launch: gridDim.x * blockDim.x == number_of_boxes

extern "C" __global__ void kernel_entry(double* boxes) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Access box parameters
    double x1 = boxes[idx * 4];
    double y1 = boxes[idx * 4 + 1];
    double x2 = boxes[idx * 4 + 2];
    double y2 = boxes[idx * 4 + 3];

    // Compute log-prior for each parameter (example: normal distribution)
    double mean_x1 = 0.5;
    double std_dev_x1 = 0.1;
    double log_prior_x1 = -0.5 * ((x1 - mean_x1) / std_dev_x1) * ((x1 - mean_x1) / std_dev_x1) - log(2 * M_PI * std_dev_x1);

    double mean_y1 = 0.5;
    double std_dev_y1 = 0.1;
    double log_prior_y1 = -0.5 * ((y1 - mean_y1) / std_dev_y1) * ((y1 - mean_y1) / std_dev_y1) - log(2 * M_PI * std_dev_y1);

    double mean_x2 = 1.5;
    double std_dev_x2 = 0.1;
    double log_prior_x2 = -0.5 * ((x2 - mean_x2) / std_dev_x2) * ((x2 - mean_x2) / std_dev_x2) - log(2 * M_PI * std_dev_x2);

    double mean_y2 = 1.5;
    double std_dev_y2 = 0.1;
    double log_prior_y2 = -0.5 * ((y2 - mean_y2) / std_dev_y2) * ((y2 - mean_y2) / std_dev_y2) - log(2 * M_PI * std_dev_y2);

    // Store the computed log-priors in shared memory
    __shared__ double shared_log_priors[4];
    shared_log_priors[threadIdx.x] = log_prior_x1;
    shared_log_priors[threadIdx.x + blockDim.x / 2] = log_prior_y1;
    shared_log_priors[threadIdx.x + blockDim.x] = log_prior_x2;
    shared_log_priors[threadIdx.x + 3 * (blockDim.x / 2)] = log_prior_y2;

    __syncthreads();

    // Write the results back to global memory
    boxes[idx * 4] = shared_log_priors[0];
    boxes[idx * 4 + 1] = shared_log_priors[1];
    boxes[idx * 4 + 2] = shared_log_priors[2];
    boxes[idx * 4 + 3] = shared_log_priors[3];

    // Introduce out-of-bounds write
    if (threadIdx.x == 0) {
        boxes[idx * 4 + 4] = 0.0;  // Out-of-bounds write
    }
}
